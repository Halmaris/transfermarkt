# Paired bootstrap intervals for the sensitivity analyses.
suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
})

# Paired percentage gains, resampling entire players across both test dates.
summarise_band <- function(part, draws, seed) {
  players <- part %>% group_by(tm_id) %>%
    summarise(base = sum(base_error), gain = sum(base_error - full_error), .groups = 'drop')
  base_total <- sum(players$base)
  gain_total <- sum(players$gain)
  delete_one <- 100 * (gain_total - players$gain) / (base_total - players$base)
  set.seed(seed)
  boot <- replicate(draws, {
    i <- sample.int(nrow(players), replace = TRUE)
    100 * sum(players$gain[i]) / sum(players$base[i])
  })
  tibble(n = nrow(part), players = nrow(players), base_mae = mean(part$base_error),
         full_mae = mean(part$full_error), gain_pct = 100 * gain_total / base_total,
         lower = unname(quantile(boot, .025)), upper = unname(quantile(boot, .975)),
         loo_min = min(delete_one), loo_max = max(delete_one))
}

value_sensitivity <- function(df, draws, seed) {
  stopifnot(!anyNA(df), !anyDuplicated(df[c('role', 'tm_id', 't')]))
  df %>% group_by(role, cutoff) %>% group_modify(function(part, key) {
    below <- part$value <= key$cutoff
    bind_rows(all = summarise_band(part, draws, seed), below = summarise_band(part[below, ], draws, seed),
              above = summarise_band(part[!below, ], draws, seed), .id = 'band')
  }) %>% ungroup()
}

args <- commandArgs(trailingOnly = TRUE)
if (length(args) == 3L && args[1] == '--league-sensitivity') {
  df <- read.csv(file('stdin'))
  stopifnot(!anyNA(df), !anyDuplicated(df[c('role', 'tm_id', 't')]))
  groups <- bind_rows(mutate(df, origin = 'pooled'), mutate(df, origin = t)) %>%
    pivot_longer(c(all, every_club, four_fifths, ten_players), names_to = 'sample', values_to = 'keep') %>%
    filter(keep == 1) %>% group_by(role, sample, origin) %>%
    group_modify(function(part, key) {
      summarise_band(part, as.integer(args[2]), as.integer(args[3])) %>%
        transmute(leagues = n_distinct(part$league[part$league != 'unknown']), n, players,
                  carried = sum(part$carried), base_mae, full_mae, gain_eur = base_mae - full_mae,
                  gain_pct, lower_pct = lower, upper_pct = upper)
    }) %>% ungroup()
  write.csv(groups, stdout(), row.names = FALSE)
  quit(save = 'no')
}
if (length(args) == 3L && args[1] == '--primary-bounds') {
  df <- read.csv(file('stdin'))
  stopifnot(!anyNA(df), !anyDuplicated(df[c('role', 'setting', 'tm_id', 't')]))
  gains <- bind_rows(mutate(df, origin = 'pooled'), mutate(df, origin = t)) %>%
    group_by(role, setting, origin) %>%
    group_modify(function(part, key) summarise_band(part, as.integer(args[2]), as.integer(args[3]))) %>%
    ungroup()
  write.csv(gains, stdout(), row.names = FALSE)
  quit(save = 'no')
}
if (length(args) == 3L && args[1] == '--value-sensitivity') {
  gains <- value_sensitivity(read.csv(file('stdin')), as.integer(args[2]), as.integer(args[3]))
  write.csv(gains, stdout(), row.names = FALSE)
  quit(save = 'no')
}
