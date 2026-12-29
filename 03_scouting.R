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
    pred <- pred %>% select(tm_id, t, h, tm_eur_t, tm_eur_h, starts_with('tm_') & ends_with(c('_0','_25','_50')))
    df <- inner_join(df, pred, by = intersect(names(df), names(pred)), relationship = 'one-to-one')
    stopifnot(nrow(df) == fit$n, !anyNA(df))
  }
  df %>% arrange(t, tm_id) %>% mutate(band = cut(tm_eur_t, c(0, 1e6, 5e6, Inf),
                                                 labels = c('up_to_1m', '1m_to_5m', 'above_5m')))
}

# Build a separate list at every origin. Exact ties use the smaller numeric player ID.
rankings <- function(df, pct) {
  x <- df[c('age', paste0(rules[-1], '_', pct))]
  # Compare original amounts to retain exact 25% and 50% increases.
  hit <- if (pct == 0) df$tm_eur_h > df$tm_eur_t else 100 * df$tm_eur_h >= (100 + pct) * df$tm_eur_t
  ord <- lapply(x, function(score) order(-score, df$tm_id)) %>% setNames(rules)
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
    total[rules] / total[['k']]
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

summarise_role <- function(group) {
  df <- read_panel(group)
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

all_results <- c(summarise_role('pole'), summarise_role('bramka'))
for (name in c('counts','contrasts','overlap','union')) {
  df <- bind_rows(lapply(all_results, '[[', name))
  stopifnot(!anyNA(df), all(is.finite(as.matrix(select(df, where(is.numeric))))))
  write.csv(df, file.path(folder, paste0('scouting-', name, '.csv')), row.names = FALSE)
}
