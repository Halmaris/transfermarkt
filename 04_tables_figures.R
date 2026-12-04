# Reproduce the main source comparison from the released aggregate errors.
suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
})
args <- commandArgs(trailingOnly = TRUE)
if (length(args) > 1) stop('Supply at most one directory of refitted aggregate tables.')
folder <- tempfile('valuation-')
dir.create(folder)
if (length(args) == 0) {
  unzip('results/published.zip', exdir = folder)
  plot_dir <- 'results/reproduced'
} else {
  files <- file.path(args[1], paste0(c('primary-scores', 'primary-validation', 'source-contrasts',
                                      'source-by-entry', 'source-entry-by-origin'), '.csv'))
  stopifnot(all(file.exists(files)), all(file.copy(files, folder)))
  plot_dir <- file.path(args[1], 'figures_tables')
}
dir.create(plot_dir, showWarnings = FALSE, recursive = TRUE)
entries <- read.csv(file.path(folder, 'source-by-entry.csv'))
scores <- read.csv(file.path(folder, 'primary-scores.csv'))
stopifnot(!anyDuplicated(entries[c('role', 'endpoint')]), all(entries$n > 0))
comparison <- entries %>%
  group_by(role) %>%
  summarise(observations = sum(n),
            carried_pct = 100 * sum(n[endpoint == 'carried']) / sum(n),
            base_eur = weighted.mean(tm_fifa_mae_eur, n),
            full_eur = weighted.mean(tm_fifa_statsbomb_mae_eur, n),
            gain_eur = weighted.mean(gain_eur, n), .groups = 'drop') %>%
  mutate(gain_pct = 100 * gain_eur / base_eur)
# These two independently stored scores must agree with the stratified reconstruction.
for (source in c('tm_fifa', 'tm_fifa_statsbomb')) {
  totals <- scores %>% filter(.data$source == .env$source) %>% arrange(role)
  actual <- comparison %>% arrange(role)
  reference <- if (source == 'tm_fifa') actual$base_eur else actual$full_eur
  stopifnot(identical(actual$role, totals$role), all(actual$observations == totals$n),
            isTRUE(all.equal(reference, totals$mae_eur, tolerance = 1e-9)))
}
write.csv(comparison, file.path(plot_dir, 'source_gain.csv'), row.names = FALSE)
print(comparison)

# A positive gain is a reduction in MAE relative to TM plus EA.
by_date <- read.csv(file.path(folder, 'source-entry-by-origin.csv')) %>%
  filter(status %in% c('new_entry', 'carried')) %>%
  mutate(role = recode(role, pole = 'Outfield', bramka = 'Goalkeepers'),
         status = recode(status, new_entry = 'Fresh quotation', carried = 'Carry-forward'),
         origin = factor(origin))
p <- ggplot(by_date, aes(x = gain_eur / 1000, y = status, colour = origin)) +
  geom_vline(xintercept = 0, colour = 'grey55') +
  geom_pointrange(aes(xmin = lower_eur / 1000, xmax = upper_eur / 1000),
                  position = position_dodge(width = 0.5), orientation = 'y') +
  facet_wrap(~role, scales = 'free_x') +
  scale_colour_manual(values = c('#15559B', '#B84B00')) +
  labs(x = 'MAE reduction (EUR thousands)', y = NULL, colour = 'Forecast origin') +
  theme_minimal(base_size = 10) + theme(legend.position = 'bottom')
ggsave(file.path(plot_dir, 'source_gain_by_origin.pdf'), p, width = 8, height = 3.2)

# Report the validation-selected model, the benchmark and three test errors.
scores %>%
  select(role, source, model, mask, val, n, mae_eur, rmse_eur, mape_proc) %>%
  write.csv(file.path(plot_dir, 'selected_models.csv'), row.names = FALSE)

# Compile the manuscript's vector figures on the same numerical inputs.
Sys.setenv(SOURCE_DATE_EPOCH = '946684800', FORCE_SOURCE_DATE = '1')
script <- normalizePath('code/stat_plots.R')
status <- system2('Rscript', c('--vanilla', shQuote(script), shQuote(folder)))
if (status != 0L) stop('Figure generation failed. See the R and TeX requirements in README.md.')
pdfs <- list.files(folder, pattern = '[.]pdf$', full.names = TRUE)
stopifnot(length(pdfs) > 0, all(file.copy(pdfs, plot_dir, overwrite = TRUE)))
message('Tables and figures written to ', plot_dir)
