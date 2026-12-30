# Rank the eight validation winners on the two original test dates.
suppressPackageStartupMessages(library(dplyr))
args <- commandArgs(trailingOnly = TRUE)
root <- args[1]
folder <- args[2]
winners <- read.csv(file.path(folder, 'primary-scores.csv')) %>% filter(source != 'persistence')
rules <- c('age', 'tm', 'tm_fifa', 'tm_statsbomb', 'tm_fifa_statsbomb')
budgets <- seq(5, 50, 5)
thresholds <- c(0, 25, 50)
stopifnot(nrow(winners) == 8, !anyDuplicated(winners[c('role', 'source')]))

# Check player identity, dates, outcomes and the archived test error before ranking.
read_panel <- function(group) {
  path <- file.path(root, 'Eksperyment_tm_kadra365_100/dane/polrocze_urazy/zbiory',
                    group, 'testowy/X_tm.csv.gz')
  df <- read.csv(path) %>% transmute(tm_id, t, age = -tm_wiek, tm_eur_t = tm_wycena_eur)
  stopifnot(!anyDuplicated(df[c('tm_id','t')]), !anyNA(df), all(df$age < 0))
  for (j in which(winners$role == group)) {
    fit <- winners[j, ]
    branch <- sub('mixture_', '', fit$model)
    path <- if (branch == 'tabular') file.path(root, 'Eksperyment_kierunek_100', group, fit$source) else
      file.path(root, 'Eksperyment_kierunek_GRU_100', group, fit$source, branch)
    pred <- read.csv(file.path(path, 'forecasts.csv.gz'))
    error <- with(pred, mean(abs(tm_eur_t * exp(y_hat) - tm_eur_h)))
    stopifnot(nrow(pred) == fit$n, nrow(df) == fit$n, !anyDuplicated(pred[c('tm_id','t')]),
              all(pred$t < pred$h), all(pred$tm_eur_t > 0), all(pred$tm_eur_h > 0),
              all(is.finite(pred$mu_up)), all(is.finite(pred$sigma_up)), all(pred$sigma_up > 0),
              all(pred$p_up >= 0 & pred$p_up <= 1), abs(error - fit$mae_eur) < .01,
              all(abs(pred$p_up + pred$p_zero + pred$p_down - 1) < 1e-5))
    # Conditional on an increase, the positive log change is lognormal.
    for (pct in thresholds) {
      tail_prob <- if (pct == 0) 1 else plnorm(log1p(pct/100), pred$mu_up, pred$sigma_up, lower.tail = FALSE)
      pred[[paste0(fit$source, '_', pct)]] <- pred$p_up * tail_prob
    }
    # Match the scalar MLP to the selected mixture's mask and recurrent inputs.
    method <- c(tabular = 'mlp', matches = 'mlp_gru', views = 'mlp_gru_odslony',
                both = 'mlp_gru_mecze_odslony')[[branch]]
    series <- if (endsWith(method, 'odslony')) 'porownanie_gru_odslon' else 'porownanie'
    scalar <- read.csv(file.path(root, 'Eksperyment_tm_kadra365_100', 'polrocze_urazy',
                                 series, group, fit$source, method, fit$mask, 'prognozy_test.csv.gz'))
    keys <- c('tm_id', 't', 'h', 'tm_eur_t', 'tm_eur_h')
    stopifnot(nrow(scalar) == fit$n, all(is.finite(scalar$y_hat)), all(is.finite(pred$y_hat)),
              all(abs(scalar$eur_hat / (scalar$tm_eur_t * exp(scalar$y_hat)) - 1) < 1e-6))
    pred <- pred %>% select(all_of(keys), median = y_hat, starts_with('tm_') & ends_with(c('_0','_25','_50'))) %>%
      inner_join(scalar %>% select(all_of(keys), scalar = y_hat), by = keys, relationship = 'one-to-one') %>%
      rename_with(~ paste0(fit$source, '_', .x), c(median, scalar))
    df <- inner_join(df, pred, by = intersect(names(df), names(pred)), relationship = 'one-to-one')
    stopifnot(nrow(df) == fit$n, !anyNA(df))
  }
  df %>% arrange(t, tm_id) %>% mutate(band = cut(tm_eur_t, c(0, 1e6, 5e6, Inf),
                                                 labels = c('up_to_1m', '1m_to_5m', 'above_5m')))
}

# Build a separate list at every origin. Exact ties use the smaller numeric player ID.
rankings <- function(df, pct, x = NULL) {
  if (is.null(x)) x <- setNames(df[c('age', paste0(rules[-1], '_', pct))], rules)
  # Compare original amounts to retain exact 25% and 50% increases.
  hit <- if (pct == 0) df$tm_eur_h > df$tm_eur_t else 100 * df$tm_eur_h >= (100 + pct) * df$tm_eur_t
  ord <- lapply(x, function(score) order(-score, df$tm_id)) %>% setNames(names(x))
  list(ord = ord, hit = hit)
}

# Random inspection has a known expected yield within each date and price band.
count_hits <- function(r, date, band, shares) {
  n <- length(r$hit)
  k <- round(n * shares / 100)
  hits <- sapply(r$ord, function(i) cumsum(r$hit[i])[k])
  hits <- matrix(hits, nrow = length(k), dimnames = list(NULL, rules))
  data.frame(origin = date, band = band, budget = shares, n, k, positives = sum(r$hit),
             random = k * mean(r$hit), hits)
}

pool_counts <- function(counts) {
  pooled <- counts %>% group_by(band, budget) %>% summarise(across(where(is.numeric), sum), .groups = 'drop') %>%
    mutate(origin = 'pooled')
  df <- bind_rows(counts, pooled)
  strat <- df %>% filter(band != 'all') %>% group_by(origin, budget) %>%
    summarise(across(where(is.numeric), sum), .groups = 'drop') %>% mutate(band = 'stratified')
  bind_rows(df, strat) %>% mutate(expected = random) %>%
    tidyr::pivot_longer(all_of(c('random', rules)), names_to = 'rule', values_to = 'hits') %>%
    mutate(precision = hits/k, recall = hits/positives, lift = hits/expected)
}

# Rebuild the 20% lists in each paired bootstrap draw, retaining repeated players.
resample_lists <- function(df, by_date, ranks, draws = 2000) {
  ids <- match(df$tm_id, sort(unique(df$tm_id)))
  players <- max(ids)
  set.seed(42)
  replicate(draws, {
    weights <- tabulate(sample.int(players, players, replace = TRUE), nbins = players)[ids]
    total <- lapply(seq_along(by_date), function(d) {
      w <- weights[by_date[[d]]]
      k <- round(sum(w)/5)
      r <- ranks[[d]]
      # Stop at the last sampled copy that fits in the list.
      hits <- vapply(r$ord, function(i) {
        v <- w[i]
        end <- findInterval(k - 1, cumsum(v)) + 1L
        keep <- seq_len(end)
        j <- i[keep]
        sum(v[keep] * r$hit[j]) - (sum(v[keep]) - k) * r$hit[i[end]]
      }, numeric(1))
      c(k = k, hits)
    }) %>% Reduce(f = '+')
    total[names(ranks[[1]]$ord)] / total[['k']]
  })
}

# Decompose each paired change in yield into newly found and displaced hits.
compare_lists <- function(r, date, pair) {
  k <- round(length(r$hit)/5)
  a <- r$ord[[pair[1]]][seq_len(k)]
  b <- r$ord[[pair[2]]][seq_len(k)]
  common <- intersect(a, b)
  hits <- which(r$hit)
  data.frame(origin = date, reference = pair[1], rule = pair[2], k = k,
             replaced = k - length(common), positives = length(hits),
             retained = sum(r$hit[common]), lost = sum(r$hit[setdiff(a,b)]),
             gained = sum(r$hit[setdiff(b,a)]), missed = length(setdiff(hits, union(a,b))))
}

# Inspect the union of shortlists, then compare rankings at an equal cost.
union_list <- function(r, date, sources) {
  k <- round(length(r$hit)/5)
  ranks <- sapply(r$ord[sources], order)
  best <- do.call(pmin, as.data.frame(ranks))
  selected <- best <= k
  # The best rank defines the fixed-budget list. Break ties by mean rank and ID.
  top <- order(best, rowMeans(ranks), seq_along(best))[seq_len(k)]
  at_cost <- function(m) vapply(r$ord[rules[-1]], function(i) sum(r$hit[i[seq_len(m)]]), numeric(1))
  data.frame(origin = date, sources = length(sources), n = length(selected), positives = sum(r$hit),
             union_k = sum(selected), union_hits = sum(r$hit[selected]),
             fixed_k = k, fixed_hits = sum(r$hit[top]),
             as.list(setNames(at_cost(sum(selected)), paste0('matched_', rules[-1]))),
             as.list(setNames(at_cost(k), paste0('fixed_', rules[-1]))))
}

summarise_role <- function(df, group) {
  by_date <- split(seq_len(nrow(df)), df$t)
  stopifnot(length(by_date) == 2, !anyNA(df$band))
  lapply(thresholds, function(pct) {
    ranks <- lapply(by_date, function(i) rankings(df[i, ], pct))
    counts <- lapply(names(by_date), function(date) {
      i <- by_date[[date]]
      bands <- split(i, df$band[i])
      tier <- lapply(names(bands), function(b) count_hits(rankings(df[bands[[b]], ], pct), date, b, 20))
      bind_rows(count_hits(ranks[[date]], date, 'all', budgets), bind_rows(tier))
    }) %>% bind_rows() %>% pool_counts() %>% mutate(role = group, threshold = pct, .before = 1)
    point <- counts %>% filter(budget == 20, origin == 'pooled', band == 'all')
    boot <- resample_lists(df, by_date, ranks)
    pairs <- combn(rules, 2, simplify = FALSE)
    contrasts <- lapply(pairs, function(pair) {
      a <- pair[1]; b <- pair[2]
      delta <- 100 * (boot[b, ] - boot[a, ])
      ci <- quantile(delta, c(.025,.975), names = FALSE)
      data.frame(role = group, threshold = pct, reference = a, rule = b,
                 gain_pp = 100 * (point$precision[point$rule == b] - point$precision[point$rule == a]),
                 low_pp = ci[1], high_pp = ci[2], draws = length(delta))
    }) %>% bind_rows()
    overlap <- lapply(names(ranks), function(date) {
      bind_rows(lapply(pairs, function(pair) compare_lists(ranks[[date]], date, pair)))
    }) %>% bind_rows()
    pooled <- overlap %>% group_by(reference, rule) %>% summarise(across(where(is.numeric), sum), .groups = 'drop') %>%
      mutate(origin = 'pooled')
    overlap <- bind_rows(overlap, pooled) %>% mutate(role = group, threshold = pct, .before = 1)
    stopifnot(with(overlap, all(retained + lost + gained + missed == positives)))
    union <- lapply(names(ranks), function(date) {
      bind_rows(union_list(ranks[[date]], date, c('tm_fifa', 'tm_fifa_statsbomb')),
                union_list(ranks[[date]], date, rules[-1]))
    }) %>% bind_rows()
    pooled <- union %>% group_by(sources) %>% summarise(across(where(is.numeric), sum), .groups = 'drop') %>%
      mutate(origin = 'pooled')
    union <- bind_rows(union, pooled) %>% mutate(role = group, threshold = pct, .before = 1)
    list(counts = counts, contrasts = contrasts, overlap = overlap, union = union)
  })
}

# Compare point forecasts and probabilities using the same inputs and sequence branches.
score_names <- c('scalar', 'median', 'up', 'tail')
score_key <- function(source, score) paste(source, score, sep = ':')

score_lists <- function(df, pct) {
  scores <- list('baseline:age' = df$age)
  for (s in rules[-1]) {
    fields <- paste0(s, '_', c('scalar', 'median', 0, pct))
    scores[score_key(s, score_names)] <- lapply(fields, function(x) df[[x]])
  }
  ranking <- rankings(df, pct, scores)
  ranking$scores <- scores
  ranking
}

# Fractional hits average uniformly over ties at the last available place.
rank_counts <- function(r, date) {
  n <- length(r$hit)
  k <- round(n * budgets / 100)
  random <- k * mean(r$hit)
  one_rule <- function(key) {
    i <- r$ord[[key]]
    z <- -r$scores[[key]][i]
    hits <- c(0, cumsum(r$hit[i]))
    before <- findInterval(z[k], z, left.open = TRUE)
    end <- findInterval(z[k], z)
    average <- hits[before + 1] + (k - before) * (hits[end + 1] - hits[before + 1]) / (end - before)
    data.frame(key, hits = hits[k + 1], tie_mean_hits = average)
  }
  lapply(names(r$ord), one_rule) %>% bind_rows() %>%
    bind_rows(data.frame(key = 'baseline:random', hits = random, tie_mean_hits = random)) %>%
    mutate(origin = date, budget = rep(budgets, length.out = n()), n = .env$n,
           k = rep(k, length.out = n()), positives = sum(r$hit), expected = rep(random, length.out = n()))
}

rank_comparison <- function(df, group, scope, pct) {
  by_date <- split(seq_len(nrow(df)), df$t)
  ranks <- lapply(by_date, function(i) score_lists(df[i, ], pct))
  counts <- lapply(names(ranks), function(d) rank_counts(ranks[[d]], d)) %>% bind_rows()
  pooled <- counts %>% group_by(key, budget) %>%
    summarise(across(c(n, k, positives, hits, tie_mean_hits, expected), sum), .groups = 'drop') %>%
    mutate(origin = 'pooled')
  point <- pooled %>% filter(budget == 20)
  precision <- setNames(point$hits / point$k, point$key)
  boot <- resample_lists(df, by_date, ranks)
  # Hold the network fixed across its three scores. Compare data sources using tail probabilities.
  pairs <- lapply(rules[-1], function(s) {
    others <- if (pct == 0) c('scalar', 'median') else c('scalar', 'median', 'up')
    data.frame(reference = score_key(s, others), rule = score_key(s, 'tail'))
  }) %>% bind_rows()
  between <- combn(score_key(rules[-1], 'tail'), 2)
  pairs <- bind_rows(pairs, data.frame(reference = between[1, ], rule = between[2, ]))
  delta <- 100 * (boot[pairs$rule, ] - boot[pairs$reference, ])
  limits <- t(apply(delta, 1, quantile, probs = c(.025, .975)))
  contrasts <- pairs %>% mutate(role = group, sample = scope, threshold = pct, budget = 20,
    gain_pp = 100 * (precision[rule] - precision[reference]), low_pp = limits[,1],
    high_pp = limits[,2], draws = ncol(boot), .before = 1)
  outcomes <- bind_rows(counts, pooled) %>%
    tidyr::separate(key, c('source','score'), sep = ':') %>%
    mutate(role = group, sample = scope, threshold = pct, precision = hits/k,
           recall = hits/positives, lift = hits/expected, .before = 1) %>%
    select(role, sample, threshold, origin, budget, source, score, n, k, positives,
           hits, tie_mean_hits, expected, precision, recall, lift)
  list(rankings = outcomes, 'rank-contrasts' = contrasts)
}

# Rank the first test cohort by the three-source probability of a 50% rise.
youth_shortlist <- function(df) {
  players <- read.csv(file.path(root, 'Transfermarkt/indeks/identyfikatory_pilkarzy.csv.gz'),
                      na.strings = c('', 'NA')) %>%
    transmute(tm_id = player_id, name = coalesce(name_dcaribou, name_salimt),
              dob = as.Date(coalesce(date_of_birth_dcaribou, date_of_birth_salimt)))
  status <- read.csv(file.path(root, 'Eksperyment_tm_kadra365_100/dane/polrocze_urazy/zbiory',
                               'pole/testowy/wynik.csv.gz')) %>%
    select(tm_id, t, h, tm_eur_t, tm_eur_h, fresh = tm_wpis_w_polroczu_h)
  june <- df %>% filter(t == '2025-06-30') %>%
    left_join(players, by = 'tm_id', relationship = 'many-to-one') %>%
    left_join(status, by = c('tm_id','t','h','tm_eur_t','tm_eur_h'), relationship = 'one-to-one')
  stopifnot(nrow(june) > 0, all(june$h == '2025-12-31'), !anyNA(june$dob), all(june$fresh %in% 0:1))

  # Use completed years at the origin and compare whole euros at the boundary.
  cap <- 5e6
  k <- 10
  pool <- june %>%
    mutate(years = 2025L - as.integer(format(dob, '%Y')) - (format(dob, '%m-%d') > '06-30')) %>%
    filter(between(years, 18, 20), tm_eur_t <= cap) %>%
    arrange(desc(tm_fifa_statsbomb_50), tm_id) %>%
    transmute(rank = row_number(), tm_id, name = if_else(rank <= k, name, ''), years,
              score = tm_fifa_statsbomb_50, start = tm_eur_t,
              forecast = start * exp(tm_fifa_statsbomb_median), end = tm_eur_h,
              fresh, hit = 2 * end >= 3 * start)
  # Use the last domestic league appearance in the six months before the ranking.
  leagues <- c('77' = 'Danish Superliga', '11' = 'La Liga', '7' = 'Ligue 1',
               '88' = 'Eliteserien', '249' = 'Superettan')
  recent <- read.csv(file.path(root, 'Proba/po_pobraniu/statsbomb_tm.csv.gz')) %>%
    filter(tm_id %in% head(pool$tm_id, k), between(sb_date, '2025-01-01', '2025-06-30')) %>%
    group_by(tm_id) %>% slice_max(sb_date) %>% ungroup() %>%
    distinct(tm_id, competition_id) %>% transmute(tm_id, league = leagues[as.character(competition_id)])
  stopifnot(nrow(recent) == k, !anyNA(recent))
  # Use the national side behind the highest documented level at the forecast date.
  teams <- read.csv(file.path(root, 'Cechy_dodatkowe/reprezentacja_v2/szczeble_panel.csv.gz')) %>%
    filter(tm_id %in% head(pool$tm_id, k), t == '2025-06-30', national_team_status == 'documented_appearance',
           appearance_by <= t) %>%
    transmute(tm_id, national_team = if_else(national_team_level == 'senior_A', paste(team, '(senior)'), team))
  stopifnot(nrow(teams) == k, !anyNA(teams), all(nzchar(teams$national_team)))
  pool <- pool %>%
    left_join(recent, by = 'tm_id', relationship = 'one-to-one') %>%
    left_join(teams, by = 'tm_id', relationship = 'one-to-one') %>%
    mutate(across(c(league, national_team), ~coalesce(.x, ''))) %>% select(-tm_id)
  stopifnot(nrow(pool) >= k, !anyNA(pool), all(nzchar(head(pool$name, k))),
            all(pool$start[pool$fresh == 0] == pool$end[pool$fresh == 0]))
  totals <- pool %>%
    summarise(n = n(), hits = sum(hit), carried = sum(fresh == 0), listed = k,
              listed_hits = sum(hit[rank <= k]), listed_carried = sum(fresh[rank <= k] == 0),
              min_age = min(years), max_age = max(years), cap_m = cap / 1e6)
  # Only the one-row summary belongs in the public archive.
  write.csv(pool, file.path(folder, 'youth-shortlist.csv'), row.names = FALSE)
  write.csv(totals, file.path(folder, 'scouting-youth-summary.csv'), row.names = FALSE)
}

# Restrict first, then rebuild each date's shortlist in the audited leagues.
compare_samples <- function(group) {
  df <- read_panel(group)
  if (group == 'pole') youth_shortlist(df)
  panels <- list(all = df)
  # Optionally use the same player dates as the league coverage analysis.
  if (length(args) == 3) {
    membership <- read.csv(args[3]) %>% filter(role == group)
    df <- inner_join(df, membership, by = c('tm_id','t'), relationship = 'one-to-one')
    stopifnot(nrow(df) == nrow(panels$all), all(df$every_club %in% 0:1))
    panels$every_club <- df %>% filter(every_club == 1)
  }
  out <- summarise_role(panels$all, group)
  for (scope in names(panels)) for (pct in thresholds) {
    out[[length(out) + 1]] <- rank_comparison(panels[[scope]], group, scope, pct)
  }
  out
}

all_results <- c(compare_samples('pole'), compare_samples('bramka'))
for (name in c('counts','contrasts','overlap','union','rankings','rank-contrasts')) {
  df <- bind_rows(lapply(all_results, '[[', name))
  stopifnot(!anyNA(df), all(is.finite(as.matrix(select(df, where(is.numeric))))))
  write.csv(df, file.path(folder, paste0('scouting-', name, '.csv')), row.names = FALSE)
}
