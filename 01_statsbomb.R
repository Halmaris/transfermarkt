#!/usr/bin/env Rscript
# Rscript --vanilla 01_statsbomb.R --help
# Download the full account scope. The June 2026 cutoff applies to the linkage index.

API_BASE <- 'https://data.statsbombservices.com/api/'
CUTOFF <- as.Date('2026-06-30')
STATSBOMB_REF <- 'b0a3004a41948b576ea0b104a9ca715130e6f3fc'
SEASON_COLS <- c('competition_id', 'competition_name', 'country_name',
                 'competition_gender', 'season_id', 'season_name')
SIDES <- c('home_team.home_team_id', 'home_team.home_team_name',
           'away_team.away_team_id', 'away_team.away_team_name')

# Compare match IDs as integers, including scientific notation in historical files.
match_keys <- function(x) {
  if (is.null(x)) return(integer())
  if (is.character(x) || is.factor(x)) {
    printed <- unique(as.character(x))
    n <- suppressWarnings(as.numeric(printed))
    pattern <- '^\\+?([0-9]+)(?:\\.([0-9]+))?(?:[eE]([+-]?[0-9]+))?$'
    parts <- regmatches(printed, regexec(pattern, printed, perl = TRUE))
    integral <- vapply(parts, function(p) {
      if (!length(p)) return(FALSE)
      digits <- paste0(p[2], p[3])
      power <- if (nzchar(p[4])) suppressWarnings(as.numeric(p[4])) else 0
      decimal <- nchar(p[2]) + power
      decimal >= nchar(digits) || (decimal > 0 && !grepl('[1-9]', substring(digits, decimal + 1)))
    }, logical(1))
    if (anyNA(printed) || !all(integral)) stop('Brakujące lub niecałkowite match_id.')
    keys <- match_keys(n)
    return(keys[match(x, printed)])
  }
  if (!is.numeric(x) || any(!is.finite(x) | x <= 0 | x > 2^53 - 1 | x != trunc(x))) {
    stop('Niepoprawne match_id. Wymagana dodatnia, dokładnie reprezentowalna liczba całkowita.')
  }
  if (any(x > .Machine$integer.max)) as.double(x) else as.integer(x)
}



load_packages <- function(output) {
  lib <- file.path(output, '.R-library', paste(R.version$major, R.version$minor, sep = '.'))
  dir.create(lib, recursive = TRUE, showWarnings = FALSE)
  .libPaths(c(lib, .libPaths()))
  needed <- c('dplyr', 'tidyr', 'readr', 'getPass', 'httr')
  missing <- needed[!vapply(needed, requireNamespace, logical(1), quietly = TRUE)]
  if (length(missing)) install.packages(missing, lib = lib, repos = 'https://cloud.r-project.org')
  if (!requireNamespace('StatsBombR', quietly = TRUE)) {
    if (!requireNamespace('remotes', quietly = TRUE)) {
      install.packages('remotes', lib = lib, repos = 'https://cloud.r-project.org')
    }
    remotes::install_github(paste0('statsbomb/StatsBombR@', STATSBOMB_REF),
                            lib = lib, upgrade = 'never', dependencies = NA)
  }
  suppressPackageStartupMessages(library(StatsBombR))
  suppressPackageStartupMessages(library(dplyr))
  Sys.setenv(R_LIBS_USER = paste(.libPaths(), collapse = .Platform$path.sep))
}

require_cols <- function(df, cols) {
  missing <- setdiff(cols, names(df))
  if (!is.data.frame(df) || length(missing)) {
    stop('Nieoczekiwana odpowiedź API. Brak pól: ', paste(missing, collapse = ', '))
  }
}

# Finish the temporary file before replacing a completed file.
write_csv <- function(df, path) {
  tmp <- tempfile(tmpdir = dirname(path))
  on.exit(unlink(tmp))
  readr::write_csv(df, tmp, na = '')
  if (!file.rename(tmp, path)) stop('Nie udało się zapisać: ', path)
}

select_seasons <- function(df) {
  require_cols(df, SEASON_COLS)
  df <- df %>% select(all_of(SEASON_COLS)) %>% distinct() %>%
    arrange(country_name, competition_name, season_name, competition_id, season_id)
  keys <- df[c('competition_id', 'season_id')]
  if (!nrow(df) || anyNA(keys) || anyDuplicated(keys)) stop('Błędny lub pusty katalog sezonów.')
  df
}

# Download events only for matches marked available.
get_matches <- function(season, username, password, getter = StatsBombR::get.matches) {
  df <- httr::with_config(httr::config(timeout = 120, failonerror = TRUE),
    getter(username, password, season_id = season$season_id, competition_id = season$competition_id,
           version = 'v6', baseurl = API_BASE, remove.deleted.matches = FALSE))
  if (is.data.frame(df) && !nrow(df)) return(data.frame())
  require_cols(df, c('match_id', 'match_status'))
  if (anyDuplicated(match_keys(df$match_id))) stop('Błędne identyfikatory meczów.')
  available <- df %>% filter(match_status == 'available')
  if (nrow(available)) require_cols(available, c('match_date', SIDES))
  message(season$competition_name, ' ', season$season_name, ' [', season$competition_id, '/',
          season$season_id, '] — dostępne mecze: ', nrow(available), '/', nrow(df))
  available
}

# Keep one row per team and available match.
team_index <- function(matches, season) {
  if (!nrow(matches)) return(NULL)
  df <- matches %>% select(match_id, match_date, all_of(SIDES)) %>%
    rename(home_team_id = home_team.home_team_id, home_team_name = home_team.home_team_name,
           away_team_id = away_team.away_team_id, away_team_name = away_team.away_team_name) %>%
    tidyr::pivot_longer(c(starts_with('home_'), starts_with('away_')),
                        names_to = c('side', '.value'), names_pattern = '(home|away)_(team_.*)') %>%
    mutate(match_date = as.Date(match_date)) %>% select(-side)
  if (anyNA(df) || any(!nzchar(df$team_name)) ||
      anyDuplicated(data.frame(match_id = match_keys(df$match_id), team_id = df$team_id))) {
    stop('Brak daty lub drużyny albo powtórzony identyfikator w meczu.')
  }
  bind_cols(season[rep(1, nrow(df)), , drop = FALSE], df)
}

event_error <- function(stage, reason, match_ids, event_ids = character(), details = NULL) {
  match_ids <- unique(match_keys(match_ids[!is.na(match_ids)]))
  event_ids <- unique(event_ids[!is.na(event_ids) & nzchar(event_ids)])
  example <- function(x) if (length(x)) paste(head(x, 4L), collapse = ', ') else 'brak'
  msg <- paste0('[', stage, '] ', reason, ' match_id: ', example(match_ids),
                '. Przykładowe UUID: ', example(event_ids), '.')
  stop(structure(list(message = msg, call = NULL, stage = stage, match_ids = match_ids,
                      event_ids = event_ids, details = details),
                 class = c('sb_event_error', 'error', 'condition')))
}

check_events <- function(df, match_ids, stage = 'raw', allow_copies = FALSE) {
  fields <- c('id', 'match_id', 'index', 'type.name')
  if (!is.data.frame(df) || !all(fields %in% names(df))) {
    event_error(stage, paste('Brak kolumn:', paste(setdiff(fields, names(df)), collapse = ', ')), match_ids)
  }
  bad <- is.na(df$id) | !nzchar(df$id) | is.na(df$match_id)
  if (any(bad)) {
    owners <- df$match_id[bad]
    if (anyNA(owners) && length(match_ids) == 1L) owners <- match_ids
    event_error(stage, 'Brak klucza zdarzenia lub meczu.', owners, df$id[bad])
  }
  if (!allow_copies && anyDuplicated(df$id)) {
    rows <- duplicated(df$id) | duplicated(df$id, fromLast = TRUE)
    keys <- unique(df[rows, c('match_id', 'id'), drop = FALSE])
    event_error(stage, 'Powtórzony UUID zdarzenia.', keys$match_id, keys$id, keys)
  }
  # Check cleaned match membership against event UUIDs.
  if (allow_copies) return(invisible(TRUE))
  expected <- match_keys(match_ids)
  found <- match_keys(df$match_id)
  missing <- setdiff(expected, found)
  extra <- setdiff(found, expected)
  if (!nrow(df) || length(missing) || length(extra)) {
    reason <- paste0('Niezgodne mecze (brakujące: ', paste(missing, collapse = ', '),
                     ', nadmiarowe: ', paste(extra, collapse = ', '), ').')
    event_error(stage, reason, c(missing, extra), df$id[found %in% extra])
  }
  invisible(TRUE)
}

# Preserve every event UUID and its match through cleaning.
check_clean_keys <- function(df, raw) {
  owner <- match(df$id, raw$id)
  extra <- is.na(owner)
  moved <- !extra & match_keys(df$match_id) != match_keys(raw$match_id)[owner]
  missing <- tabulate(owner, nbins = nrow(raw)) == 0L
  if (any(extra) || any(moved) || any(missing)) {
    changed <- extra | moved
    reason <- sprintf('Brak %d UUID, nowe wiersze %d, wiersze z innym meczem %d.',
                      sum(missing), sum(extra), sum(moved))
    event_error('allclean', reason,
                c(raw$match_id[missing], df$match_id[changed], raw$match_id[owner[moved]]),
                c(raw$id[missing], df$id[changed]))
  }
}

# Goalkeeper and freeze-frame joins can duplicate a shot.
# Compare all retained columns before collapsing duplicates.
collapse_clean_copies <- function(df) {
  copies <- df[FALSE, c('match_id', 'id'), drop = FALSE]
  copies$n <- integer()
  if (anyDuplicated(df$id)) {
    rows <- which(duplicated(df$id) | duplicated(df$id, fromLast = TRUE))
    groups <- split(rows, df$id[rows])
    conflicts <- lapply(groups, function(i) {
      fields <- names(df)[vapply(df, function(x) length(unique(x[i])) > 1L, logical(1))]
      if (length(unique(match_keys(df$match_id[i]))) == 1L) fields <- setdiff(fields, 'match_id')
      fields
    })
    bad <- lengths(conflicts) > 0L
    if (any(bad)) {
      i <- vapply(groups[bad], `[[`, integer(1), 1L)
      details <- df[i, c('match_id', 'id'), drop = FALSE]
      details$fields <- vapply(conflicts[bad], paste, collapse = ', ', FUN.VALUE = character(1))
      event_error('allclean', paste('Rozbieżne kopie zdarzenia. Pola pierwszego konfliktu:',
                                    details$fields[1]), details$match_id, details$id, details)
    }
    copies <- df[vapply(groups, `[[`, integer(1), 1L), c('match_id', 'id'), drop = FALSE]
    copies$n <- unname(lengths(groups))
    df <- df[-unlist(lapply(groups, function(i) i[-1L]), use.names = FALSE), , drop = FALSE]
  }
  list(data = df, copies = copies)
}

# Clean the whole season once, then drop lists and the 41 excluded fields.
clean_season <- function(df, matches, season, exclusions, cleaner = StatsBombR::allclean) {
  check_events(df, matches$match_id)
  raw <- df[c('match_id', 'id')]
  match_ids <- match_keys(matches$match_id)
  if (anyDuplicated(match_ids)) {
    event_error('raw', 'Powtórzony mecz w metadanych.', match_ids[duplicated(match_ids)])
  }
  df <- tryCatch(cleaner(df), error = function(e) {
    if (inherits(e, 'sb_event_error')) stop(e)
    event_error('allclean', paste('Pakiet przerwał czyszczenie sezonu', season$competition_id[1],
                                  '/', season$season_id[1], 'przed zwróceniem danych. Mecz nieustalony.',
                                  conditionMessage(e)), integer())
  })
  check_events(df, matches$match_id, stage = 'allclean', allow_copies = TRUE)
  check_clean_keys(df, raw)
  df <- df %>% select(-where(is.list), -any_of(exclusions))
  result <- collapse_clean_copies(df)
  df <- result$data
  copies <- result$copies
  rm(result)
  meta <- c('match_date', 'match_week', 'home_score', 'away_score', SIDES)
  owner <- match(match_keys(df$match_id), match_ids)
  for (k in intersect(setdiff(meta, names(df)), names(matches))) df[[k]] <- matches[[k]][owner]
  for (k in setdiff(c('country_name','competition_name','season_name','season_id','competition_id'), names(df))) {
    df[[k]] <- season[[k]][1]
  }
  if (nrow(df) != nrow(raw)) event_error('allclean', 'Inna liczba zdarzeń po uzgodnieniu kopii.', matches$match_id)
  attr(df, 'sb_event_copies') <- copies
  df
}

# A single-match request exposes HTTP errors hidden by parallel downloads.
get_one_match <- function(username, password, match_id) {
  df <- httr::with_config(httr::config(timeout = 120, failonerror = TRUE),
    StatsBombR::get.events(username, password, match_id, version = 'v10', baseurl = API_BASE))
  # Apply the same technical field exclusions as allevents().
  df %>% select(-any_of(paste0('shot', 1:20)))
}

# Handle both libcurl and httr download failures.
access_denied <- function(e) {
  !inherits(e, 'sb_event_error') && (inherits(e, c('http_401', 'http_403')) ||
    grepl('\\b(401|403|unauthori[sz]ed|forbidden)\\b', conditionMessage(e), ignore.case = TRUE))
}

# Save partial results only for an incomplete season.
save_partial <- function(df, path) {
  tmp <- tempfile(tmpdir = dirname(path))
  on.exit(unlink(tmp))
  saveRDS(df, tmp, compress = FALSE)
  if (!file.rename(tmp, path)) stop('Nie udało się zapisać części sezonu: ', path)
}

# Older and newer indexes encode match IDs differently.
combine_events <- function(parts) {
  parts <- Filter(function(x) !is.null(x) && nrow(x) > 0L, parts)
  numeric_id <- vapply(parts, function(x) is.numeric(x$match_id), logical(1))
  if (any(numeric_id) && !all(numeric_id)) {
    for (i in which(numeric_id)) {
      parts[[i]]$match_id <- sprintf('%.0f', match_keys(parts[[i]]$match_id))
    }
  }
  bind_rows(parts)
}

# Retry rejected matches while keeping validated matches.
validated_batch <- function(df, requested) {
  if (!nrow(df)) return(df)
  require_cols(df, c('match_id', 'id', 'index', 'type.name'))
  if (anyNA(df$match_id)) {
    message('Odpowiedź zawiera wiersz bez match_id. Ponawiam identyfikowalne zapytania.')
    return(df[0, , drop = FALSE])
  }
  if (!all(match_keys(unique(df$match_id)) %in% match_keys(requested))) stop('API zwróciło niezamówiony mecz.')
  while (nrow(df)) {
    issue <- tryCatch(check_events(df, unique(df$match_id)), sb_event_error = identity)
    if (!inherits(issue, 'sb_event_error')) break
    message(conditionMessage(issue))
    bad <- intersect(match_keys(unique(df$match_id)), match_keys(issue$match_ids))
    if (!length(bad)) return(df[0, , drop = FALSE])
    df <- df[!match_keys(df$match_id) %in% bad, , drop = FALSE]
  }
  df
}

download_season <- function(matches, season, username, password, cores, exclusions, path,
                            getter = StatsBombR::allevents, cleaner = StatsBombR::allclean,
                            one_getter = get_one_match) {
  ids <- match_keys(matches$match_id)
  partial <- paste0(path, '.partial.rds')
  df <- tibble::tibble()
  if (file.exists(partial)) {
    df <- readRDS(partial)
    unexpected <- setdiff(match_keys(unique(df$match_id)), ids)
    if (length(unexpected)) {
      stop('Punkt wznowienia zawiera mecze spoza docelowego terminarza: ',
           paste(unexpected, collapse = ', '), '. Zachowano ', partial)
    }
    retry <- attr(df, 'sb_retry_matches', exact = TRUE)
    attr(df, 'sb_retry_matches') <- NULL
    df <- df %>% filter(match_keys(match_id) %in% setdiff(ids, match_keys(retry)))
    df <- validated_batch(df, ids)
    message('Wznowienie części sezonu: ', length(unique(df$match_id)), '/', length(ids), ' meczów.')
  }
  missing <- setdiff(ids, match_keys(unique(df[['match_id']])))
  if (length(missing) && (!file.exists(partial) || length(missing) > 1L)) {
    workers <- min(cores, length(missing))
    message('Pobieranie ', basename(path), ' — ', length(missing), ' meczów, ', workers, ' procesów.')
    start <- proc.time()[['elapsed']]
    batch <- tryCatch(getter(username = username, password = password, matches = missing,
                      parallel = TRUE, cores = workers, version = 'v10', baseurl = API_BASE),
                      error = function(e) {
                        if (access_denied(e)) stop(e)
                        message('Błąd równoległego pobrania: ', conditionMessage(e),
                                '. Ponawiam brakujące mecze pojedynczo.')
                        NULL
                      })
    if (!is.null(batch) && nrow(batch)) {
      batch <- validated_batch(batch, missing)
      df <- if (nrow(df)) combine_events(list(df, batch)) else batch
      rm(batch)
    }
    message('Pobieranie równoległe: ', round(proc.time()[['elapsed']] - start, 1), ' s.')
    missing <- setdiff(ids, match_keys(unique(df[['match_id']])))
    if (length(missing) && nrow(df)) save_partial(df, partial)
  }
  if (length(missing)) {
    message('Liczba brakujących meczów: ', length(missing), '. Identyfikatory: ', paste(missing, collapse = ', '))
    for (attempt in 1:2) {
      # Preserve recovered matches if the next parallel batch fails.
      for (chunk in split(missing, ceiling(seq_along(missing) / 16L))) {
        denied <- NULL
        recovered <- lapply(chunk, function(id) {
          if (!is.null(denied)) return(NULL)
          tryCatch({
            result <- one_getter(username, password, id)
            check_events(result, id)
            result
          }, error = function(e) {
            reason <- paste0('Mecz ', id, ', próba ', attempt, ': ', conditionMessage(e))
            if (access_denied(e)) denied <<- reason
            message(reason)
            NULL
          })
        })
        if (any(!vapply(recovered, is.null, logical(1)))) {
          df <- combine_events(c(list(df), recovered))
          missing <- setdiff(ids, match_keys(unique(df$match_id)))
          save_partial(df, partial)
        }
        if (!is.null(denied)) stop(denied, '. Przerwano kolejne próby dostępu.')
      }
      if (!length(missing)) break
    }
    if (length(missing)) return(missing)
  }
  # Restore the catalogue order without changing within-match event order.
  if (!identical(unique(match_keys(unique(df$match_id))), ids)) {
    df <- df[order(match(match_keys(df$match_id), ids), method = 'radix'), , drop = FALSE]
  }
  message('Komplet ', length(ids), ' meczów. Trwa allclean().')
  start <- proc.time()[['elapsed']]
  cleaned <- tryCatch(clean_season(df, matches, season, exclusions, cleaner),
                      error = function(e) e)
  if (inherits(cleaned, 'error')) {
    retry <- intersect(ids, match_keys(cleaned$match_ids))
    attr(df, 'sb_retry_matches') <- retry
    save_partial(df, partial)
    message('Kontrola sezonu ', basename(path), ': ', conditionMessage(cleaned),
            '\nSurowy sezon zachowano w ', partial, '. CSV będzie zapisany po weryfikacji.')
    return(if (length(retry)) retry else ids)
  }
  rm(df)
  copies <- attr(cleaned, 'sb_event_copies', exact = TRUE)
  if (!is.null(copies) && nrow(copies)) {
    audit <- file.path(dirname(dirname(path)), 'indeks', 'kontrola_zdarzen')
    dir.create(audit, recursive = TRUE, showWarnings = FALSE)
    write_csv(copies, file.path(audit, basename(path)))
    message('Scalono identyczne po redukcji kopie dla ', nrow(copies), ' zdarzeń. Wykaz: ',
            file.path(audit, basename(path)))
  }
  message('allclean() i metadane: ', round(proc.time()[['elapsed']] - start, 1), ' s. Trwa zapis CSV.')
  start <- proc.time()[['elapsed']]
  write_csv(cleaned, path)
  message('Zapis CSV: ', round(proc.time()[['elapsed']] - start, 1), ' s.')
  if (file.exists(partial)) unlink(partial)
  invisible(ids[0])
}

# Verify stored keys before resuming.
finished_season <- function(path, match_ids, season, exclusions) {
  if (!file.exists(path)) return(FALSE)
  fields <- c('id', 'match_id', 'competition_id', 'season_id')
  tryCatch({
    header <- names(readr::read_csv(path, n_max = 0, show_col_types = FALSE, progress = FALSE))
    if (!all(c(fields, 'index', 'type.name') %in% header) || any(exclusions %in% header)) return(FALSE)
    df <- readr::read_csv(path, col_select = all_of(fields), progress = FALSE, show_col_types = FALSE,
                          col_types = readr::cols(.default = readr::col_character()))
    nrow(df) > 0L && !nrow(readr::problems(df)) && !anyNA(df) && all(nzchar(df$id)) &&
      !anyDuplicated(df$id) && setequal(match_keys(unique(df$match_id)), match_keys(match_ids)) &&
      all(df$competition_id == as.character(season$competition_id)) &&
      all(df$season_id == as.character(season$season_id))
  }, error = function(e) FALSE)
}

# Verify archive members and CRCs before replacing the ZIP.
archive_seasons <- function(paths, output, keep_csv = FALSE) {
  tmp <- tempfile(pattern = '.zdarzenia-', tmpdir = output, fileext = '.zip')
  on.exit(unlink(tmp))
  previous <- setwd(dirname(paths[1]))
  on.exit(setwd(previous), add = TRUE)
  filenames <- basename(paths)
  message('Pakuję ', length(paths), ' zweryfikowanych CSV. Następnie sprawdzę CRC każdego pliku.')
  status <- utils::zip(tmp, filenames, flags = '-q -6')
  if (status != 0L || system2('unzip', c('-tqq', shQuote(tmp))) != 0L) stop('Błąd integralności ZIP.')
  listed <- system2('unzip', c('-Z1', shQuote(tmp)), stdout = TRUE)
  if (!identical(sort(listed), sort(filenames))) stop('ZIP nie zawiera wszystkich sezonów.')
  if (!file.rename(tmp, file.path(output, 'zdarzenia.zip'))) stop('Nie można zapisać zdarzenia.zip.')
  if (!keep_csv && any(!file.remove(paths))) warning('Nie udało się usunąć części roboczych CSV po walidacji.')
}

main <- function(args = commandArgs(trailingOnly = TRUE)) {
  if ('--help' %in% args) {
    cat('Rscript --vanilla 01_statsbomb.R [--tylko-indeks | --wznow | --lokalne-archiwum | --usun-kopie-po-weryfikacji] [katalog_wynikowy]\n',
        '--wznow: wykorzystaj zapisany katalog i pobierz tylko brakujące sezony.\n',
        '--lokalne-archiwum: sprawdź lokalne CSV i utwórz ZIP, zachowując CSV; bez logowania i sieci.\n',
        '--usun-kopie-po-weryfikacji: porównaj CSV z istniejącym ZIP bajt po bajcie i usuń zweryfikowane duplikaty.\n',
        'Domyślnie: ~/DaneSportowe/WycenaPilkarzy/StatsBomb\n', sep = '')
    return(invisible(NULL))
  }
  index_only <- '--tylko-indeks' %in% args
  resume <- '--wznow' %in% args
  local_only <- '--lokalne-archiwum' %in% args
  cleanup <- '--usun-kopie-po-weryfikacji' %in% args
  if (sum(index_only, resume, local_only, cleanup) > 1L) stop('Wybierz tylko jeden tryb.')
  args <- args[!args %in% c('--tylko-indeks', '--wznow', '--lokalne-archiwum', '--usun-kopie-po-weryfikacji')]
  if (length(args) > 1 || any(startsWith(args, '--'))) stop('Nieznany argument. Użyj --help.')
  output <- path.expand(if (length(args)) args[1] else '~/DaneSportowe/WycenaPilkarzy/StatsBomb')
  dir.create(output, recursive = TRUE, showWarnings = FALSE)
  output <- normalizePath(output, mustWork = TRUE)
  lock <- file.path(output, '.pobieranie.lock')
  if (!dir.create(lock, showWarnings = FALSE)) {
    stop('Katalog jest używany przez inny proces. Blokada: ', lock)
  }
  on.exit(unlink(lock, recursive = TRUE), add = TRUE)
  writeLines(as.character(Sys.getpid()), file.path(lock, 'pid'))
  if (local_only || cleanup) {
    lib <- file.path(output, '.R-library', as.character(getRversion()))
    .libPaths(c(lib, .libPaths()))
    suppressPackageStartupMessages(library(dplyr))
  } else load_packages(output)
  exclusions <- c(
    'milliseconds', 'StartOfPossession', 'TimeInPoss',
    'TimeToPossEnd', 'pass.pass_cluster_id', 'pass.pass_cluster_label',
    'pass.pass_cluster_probability', 'duel.hops_rating', 'duel.hops_raw_rating',
    'duel.hops_opponent_rating', 'duel.hops_opponent_raw_rating', 'defensive_responsibility.probability_sum',
    'obv_for_before', 'obv_for_after', 'obv_for_net',
    'obv_against_before', 'obv_against_after', 'obv_against_net',
    'shot_impact_height', 'player.name.GK', 'player.id.GK',
    'location.x.GK', 'location.y.GK', 'DistToGoal',
    'DistToKeeper', 'AngleToGoal', 'AngleToKeeper',
    'AngleDeviation', 'avevelocity', 'DistSGK',
    'density', 'density.incone', 'distance.ToD1',
    'distance.ToD2', 'AttackersBehindBall', 'DefendersBehindBall',
    'DefendersInCone', 'InCone.GK', 'DefArea',
    'distance.ToD1.360', 'distance.ToD2.360'
  )
  if (length(exclusions) != 41L || anyDuplicated(exclusions)) stop('Niepoprawna lista 41 pól.')
  if (!index_only && any(!nzchar(Sys.which(c('zip', 'unzip'))))) stop('Wymagane są zip i unzip.')
  if (local_only || cleanup) {
    return(resume_catalog(output, NULL, NULL, 1L, exclusions, local_only = TRUE, cleanup = cleanup))
  }
  cat('Login StatsBomb (e-mail): ')
  con <- file('stdin', open = 'r')
  username <- trimws(readLines(con, n = 1L, warn = FALSE))
  close(con)
  password <- getPass::getPass(msg = 'Hasło StatsBomb: ')
  if (length(username) != 1L || !nzchar(username) || length(password) != 1L || !nzchar(password)) {
    stop('Login i hasło nie mogą być puste.')
  }
  cores <- parallel::detectCores()
  if (is.na(cores)) cores <- 2L
  if (resume) return(resume_catalog(output, username, password, cores, exclusions))
  competitions <- httr::with_config(httr::config(timeout = 120, failonerror = TRUE),
    StatsBombR::competitions(username, password, version = 'v4', baseurl = API_BASE))
  seasons <- select_seasons(competitions)
  # Create the account catalogue before downloading events.
  matches <- lapply(seq_len(nrow(seasons)), function(i) get_matches(seasons[i, ], username, password))
  indices <- lapply(seq_len(nrow(seasons)), function(i) team_index(matches[[i]], seasons[i, ]))
  # Keep ASCII archive names and original labels in the catalogue.
  catalog <- seasons %>% mutate(
    available_matches = vapply(matches, nrow, integer(1)),
    event_file = paste(competition_id, season_id, country_name, competition_name, season_name, sep = '_'),
    event_file = if_else(available_matches > 0L,
                         paste0(gsub('[^A-Za-z0-9_-]+', '_', event_file), '.csv'), NA_character_))
  ind <- file.path(output, 'indeks')
  dir.create(ind, showWarnings = FALSE)
  write_csv(catalog, file.path(ind, 'ligi_sezony.csv'))
  df <- bind_rows(indices)
  if (!nrow(df)) stop('Konto nie udostępniło żadnego meczu ze zdarzeniami.')
  df <- df %>% filter(match_date <= CUTOFF) %>%
    arrange(competition_id, season_id, match_date, match_id, team_id)
  write_csv(df, file.path(ind, 'kluby_mecze_do_2026-06-30.csv'))
  for (i in which(catalog$available_matches > 0)) {
    save_targets(matches[[i]], output, catalog$event_file[i])
  }
  if (index_only) return(invisible(NULL))

  download_catalog(catalog, matches, output, username, password, cores, exclusions)
}

# Historical catalogues have exact IDs through June and counts thereafter.
resume_match_ids <- function(matches, known, expected, allow_growth = FALSE) {
  require_cols(matches, c('match_id', 'match_date'))
  dates <- as.Date(matches$match_date)
  ids <- match_keys(matches$match_id)
  known <- match_keys(known)
  if (anyNA(dates) || anyNA(ids) || any(!nzchar(ids)) || anyDuplicated(ids)) {
    stop('Terminarz zawiera brakującą datę lub nieprawidłowe/powtórzone match_id.')
  }
  prior <- ids[dates <= CUTOFF]
  missing <- setdiff(known, prior)
  added <- setdiff(prior, known)
  if (length(missing) || length(added)) {
    stop('Różnica w ID do 30.06.2026. Brakujące: ', toString(missing),
         '. Dodatkowe: ', toString(added), '.')
  }
  if (length(ids) < expected || (!allow_growth && length(ids) != expected)) {
    stop('Katalog miał ', expected, ' meczów, obecny terminarz ma ', length(ids),
         ' (do 30.06: ', length(prior), '). Nie potwierdzono pełnego zakresu sezonu.')
  }
  if (length(ids) > expected) {
    message('Aktualizacja terminarza poza badanym okresem. Wcześniej ', expected,
            ', obecnie ', length(ids), ' meczów. Dokładna lista ', length(prior),
            ' ID do 30.06.2026 jest zgodna. Zakres pobrania obejmuje cały ten terminarz.')
  }
  ids
}

target_path <- function(output, filename) file.path(output, 'indeks', 'terminarze', filename)

# The saved fixture list restores the match scope for resumed runs.
save_targets <- function(matches, output, filename) {
  target <- target_path(output, filename)
  cols <- c('match_id', 'match_date', 'match_week', 'home_score', 'away_score', SIDES)
  selected <- matches %>% select(any_of(cols)) %>%
    mutate(w_badaniu = as.Date(match_date) <= CUTOFF)
  dir.create(dirname(target), recursive = TRUE, showWarnings = FALSE)
  write_csv(selected, target)
}

read_targets <- function(path) {
  readr::read_csv(path, show_col_types = FALSE, progress = FALSE,
                  col_types = readr::cols(match_id = readr::col_character(),
                                          match_date = readr::col_date()))
}

# Check stored seasons against dated IDs and the original total count.
valid_stored <- function(path, season, known, output, exclusions) {
  target <- target_path(output, season$event_file)
  ids <- known
  if (file.exists(target)) {
    ids <- resume_match_ids(read_targets(target), known, season$available_matches, TRUE)
  } else if (length(known) != season$available_matches) {
    dates <- readr::read_csv(path, col_select = c(match_id, match_date), show_col_types = FALSE,
                             col_types = readr::cols(.default = readr::col_character())) %>%
      mutate(match_id = match_keys(match_id)) %>% distinct()
    ids <- resume_match_ids(dates, known, season$available_matches)
  }
  finished_season(path, ids, season, exclusions)
}

resume_catalog <- function(output, username, password, cores, exclusions,
                           matcher = get_matches, downloader = download_season, local_only = FALSE,
                           cleanup = FALSE) {
  ind <- file.path(output, 'indeks')
  catalog <- readr::read_csv(file.path(ind, 'ligi_sezony.csv'), show_col_types = FALSE,
                             col_types = readr::cols(season_name = readr::col_character()))
  require_cols(catalog, c(SEASON_COLS, 'available_matches', 'event_file'))
  if (anyNA(catalog$available_matches) || any(catalog$available_matches < 0)) stop('Błędny katalog sezonów.')
  catalog <- catalog %>% filter(available_matches > 0)
  files <- catalog$event_file
  keys <- paste(catalog$competition_id, catalog$season_id, sep = '/')
  if (!length(files) || anyNA(files) || any(!grepl('^[A-Za-z0-9_-]+[.]csv$', files)) ||
      anyDuplicated(files) || anyDuplicated(keys)) stop('Błędne nazwy plików lub powtórzone sezony w katalogu.')
  paths <- file.path(output, 'sezony', files)
  zipfile <- file.path(output, 'zdarzenia.zip')
  known <- readr::read_csv(file.path(ind, 'kluby_mecze_do_2026-06-30.csv'), show_col_types = FALSE,
                           col_select = c(competition_id, season_id, match_id),
                           col_types = readr::cols(match_id = readr::col_character())) %>%
    mutate(match_id = match_keys(match_id)) %>% distinct()
  season_keys <- paste(known$competition_id, known$season_id, sep = '/')
  if (anyNA(known) || !all(season_keys %in% keys)) stop('Indeks meczów zawiera nieznane sezony lub puste ID.')
  known_ids <- split(match_keys(known$match_id), season_keys)
  if (cleanup && !file.exists(zipfile)) stop('Usunięcie kopii wymaga gotowego zdarzenia.zip.')
  if (file.exists(zipfile)) {
    listed <- system2('unzip', c('-Z1', shQuote(zipfile)), stdout = TRUE)
    if (!identical(sort(listed), sort(files))) stop('Istniejący ZIP ma inną listę sezonów niż katalog.')
    scratch <- tempfile('kontrola_zip_')
    dir.create(scratch)
    on.exit(unlink(scratch, recursive = TRUE), add = TRUE)
    present <- file.exists(paths)
    tracked <- c(zipfile, paths[present])
    stamp <- function() file.info(tracked)[c('size', 'mtime', 'ctime')]
    initial <- stamp()
    for (i in seq_along(files)) {
      message('[', i, '/', length(files), '] Kontrola ZIP ', files[i])
      # Extract one season at a time to verify its archive CRC.
      status <- system2('unzip', c('-qq', shQuote(zipfile), shQuote(files[i]), '-d', shQuote(scratch)))
      member <- file.path(scratch, files[i])
      if (status != 0L || !valid_stored(member, catalog[i, ], known_ids[[keys[i]]], output, exclusions)) {
        stop('Niepoprawne dane w istniejącym ZIP: ', files[i], '. Zachowano archiwum.')
      }
      if (cleanup && present[i] && system2('cmp', c('-s', shQuote(paths[i]), shQuote(member))) != 0L) {
        stop('Zawartość CSV różni się od ZIP: ', files[i], '. Zachowano wszystkie kopie.')
      }
      unlink(member)
    }
    message('Zweryfikowano ID i integralność archiwum: ', zipfile, ' (', length(files), ' sezonów).')
    if (cleanup) {
      if (!identical(initial, stamp())) stop('Pliki zmieniły się podczas kontroli. Zachowano kopie.')
      if (any(!file.remove(paths[present]))) stop('Nie udało się usunąć części identycznych kopii.')
      message('Usunięto ', sum(present), ' identycznych kopii CSV.')
    }
    return(invisible(NULL))
  }
  missing <- which(!file.exists(paths))
  if (local_only && length(missing)) stop('Brak lokalnych CSV: ', toString(files[missing]))
  failed <- tibble::tibble(event_file = character(), reason = character())
  failures_file <- file.path(ind, 'bledy_wznowienia.csv')
  message('Wznowienie: ', length(files) - length(missing), '/', length(files),
          ' plików na dysku; sezonów do pobrania: ', length(missing), '.')
  recover <- function(i) {
    tryCatch({
      season <- catalog[i, , drop = FALSE]
      target <- target_path(output, files[i])
      matches <- if (file.exists(target)) read_targets(target) else matcher(season, username, password)
      resume_match_ids(matches, known_ids[[keys[i]]], season$available_matches, allow_growth = TRUE)
      if (file.exists(paths[i])) {
        stored <- readr::read_csv(paths[i], col_select = match_id, show_col_types = FALSE,
                                  col_types = readr::cols(.default = readr::col_character()))
        other <- setdiff(match_keys(unique(stored$match_id)), match_keys(matches$match_id))
        if (length(other)) stop('Zachowano dotychczasowy CSV. Ma ID spoza nowego terminarza: ', toString(other))
      }
      if (!file.exists(target)) save_targets(matches, output, files[i])
      message(files[i], ': ', nrow(matches), ' meczów, w tym ',
              sum(as.Date(matches$match_date) <= CUTOFF), ' do 30.06.2026.')
      download_catalog(season, list(matches), output, username, password, cores, exclusions,
                       downloader = downloader, archive = FALSE)
    }, error = function(e) {
      reason <- conditionMessage(e)
      failed <<- bind_rows(failed, tibble::tibble(event_file = files[i], reason = reason))
      write_csv(failed, failures_file)
      if (access_denied(e)) stop(files[i], ' — ', reason, '\nSzczegóły: ', failures_file, call. = FALSE)
      message(files[i], ' — ', reason)
    })
  }
  report_failures <- function() {
    if (nrow(failed)) stop('Niepełne sezony. ', paste(failed$event_file, failed$reason,
          sep = ' — ', collapse = '\n'), '\nSzczegóły: ', failures_file, call. = FALSE)
  }
  for (i in missing) recover(i)
  report_failures()
  message('Sprawdzam kompletność ', length(files), ' sezonów przed utworzeniem ZIP.')
  for (i in setdiff(seq_along(paths), missing)) {
    message('[', i, '/', length(files), '] Kontrola ', files[i])
    valid <- tryCatch(valid_stored(paths[i], catalog[i, ], known_ids[[keys[i]]], output, exclusions),
                      error = function(e) { message(conditionMessage(e)); FALSE })
    if (!valid && local_only) stop('Lokalny CSV nie przeszedł kontroli: ', paths[i], '. Zachowano wszystkie pliki.')
    if (!valid) recover(i)
  }
  report_failures()
  if (file.exists(failures_file)) write_csv(failed, failures_file)
  gaps_file <- file.path(ind, 'brakujace_mecze.csv')
  if (file.exists(gaps_file)) {
    write_csv(tibble::tibble(competition_id = character(), season_id = character(),
                             match_id = character()), gaps_file)
  }
  archive_seasons(paths, output, keep_csv = local_only)
  message('Gotowe: ', zipfile)
}

download_catalog <- function(catalog, matches, output, username, password, cores, exclusions,
                             downloader = download_season, archive = TRUE) {
  work <- file.path(output, 'sezony')
  dir.create(work, showWarnings = FALSE)
  paths <- character()
  failures <- character()
  gaps_file <- file.path(output, 'indeks', 'brakujace_mecze.csv')
  gaps <- if (file.exists(gaps_file)) {
    readr::read_csv(gaps_file, col_types = 'ccc', show_col_types = FALSE)
  } else {
    tibble::tibble(competition_id = character(), season_id = character(), match_id = character())
  }
  for (i in which(catalog$available_matches > 0L)) {
    season <- catalog[i, SEASON_COLS, drop = FALSE]
    path <- file.path(work, catalog$event_file[i])
    missing <- integer()
    if (finished_season(path, matches[[i]]$match_id, season, exclusions)) {
      message('Wznowienie — zweryfikowano gotowy sezon: ', basename(path))
    } else {
      recent <- character()
      missing <- withCallingHandlers(
        downloader(matches[[i]], season, username, password, cores, exclusions, path),
        message = function(m) recent <<- tail(c(recent, trimws(conditionMessage(m))), 3L))
      if (!length(missing) && !finished_season(path, matches[[i]]$match_id, season, exclusions)) {
        stop('Zapisany plik nie przeszedł kontroli zdarzeń: ', path)
      }
    }
    same_season <- gaps$competition_id == as.character(season$competition_id) &
      gaps$season_id == as.character(season$season_id)
    if (any(same_season) || length(missing)) {
      gaps <- gaps[!same_season, ]
      if (length(missing)) {
        failures <- c(failures, paste0(basename(path), ': brakujące/zakwestionowane match_id: ',
                       paste(missing, collapse = ', '), '. ', paste(recent, collapse = ' ')))
        gaps <- bind_rows(gaps, tibble::tibble(competition_id = as.character(season$competition_id),
                          season_id = as.character(season$season_id), match_id = as.character(match_keys(missing))))
        message('Sezon pozostaje niepełny. Zapisuję brakujące ID i przechodzę do kolejnego sezonu.')
      }
      write_csv(gaps, gaps_file)
    }
    paths <- c(paths, path)
  }
  if (length(failures) || !all(file.exists(paths))) {
    stop(paste(failures, collapse = '\n'), '\nWykaz ID: ', gaps_file)
  }
  if (archive) {
    archive_seasons(paths, output)
    message('Gotowe: ', file.path(output, 'zdarzenia.zip'))
  }
}

if (sys.nframe() == 0L) main()
