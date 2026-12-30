# Reproduce the source comparison and typeset the study figures.
suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(ggplot2)
})

# Retain the same display and units when regenerating from public aggregates.
scouting_labels <- c(random = 'Random', age = 'Youngest first', tm = 'TM', tm_fifa = 'TM + EA',
                     tm_statsbomb = 'TM + SB', tm_fifa_statsbomb = 'TM + EA + SB')

scouting_table <- function(df) {
  key <- names(scouting_labels)
  labels <- unname(scouting_labels)
  d <- df %>% filter(origin == 'pooled', budget == 20, band == 'all')
  stopifnot(nrow(d) == 36, !anyDuplicated(d[c('role', 'threshold', 'rule')]),
            all(abs(d$precision - d$hits/d$k) < 1e-10), all(abs(d$recall - d$hits/d$positives) < 1e-10),
            all(abs(d$lift - d$hits/d$expected) < 1e-10))
  row <- function(x) paste0(paste(x, collapse = ' & '), ' \\\\')
  head <- c('\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}ll*{9}{r}@{}}', '\\toprule',
            row(c('\\theadspan{Role}', '\\theadspan{Ranking}', '\\multicolumn{3}{c}{Any increase}',
                  '\\multicolumn{3}{c}{At least 25\\%}', '\\multicolumn{3}{c}{At least 50\\%}')),
            '\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(l){9-11}',
            row(c('', '', rep(c('P $\\uparrow$', 'R $\\uparrow$', 'Lift $\\uparrow$'),3))), '\\midrule')
  block <- function(group, label) {
    part <- d %>% filter(role == group) %>% group_by(threshold) %>%
      mutate(best = hits == max(hits)) %>% ungroup()
    heading <- paste0('\\multirow[c]{', length(key), '}{*}{', label, '}')
    lines <- vapply(seq_along(key), function(j) {
      z <- part %>% filter(rule == key[j]) %>% arrange(threshold)
      values <- cbind(sprintf('%.1f', 100*z$precision), sprintf('%.1f', 100*z$recall), sprintf('%.2f', z$lift))
      mask <- matrix(z$best, nrow = 3, ncol = 3)
      values[mask] <- paste0('\\textbf{', values[mask], '}')
      row(c(if (j == 1) heading else '', labels[j], as.vector(t(values))))
    }, character(1))
    lines
  }
  count <- function(x) format(unique(x), big.mark = ',', scientific = FALSE, trim = TRUE)
  sizes <- function(group) {
    part <- d %>% filter(role == group)
    paste(count(part$k), 'of', count(part$n))
  }
  note <- paste0('\\par\\smallskip\\raggedright Shortlisted player--dates: ', sizes('pole'),
                 ' outfield and ', sizes('bramka'), ' goalkeeper observations.')
  c(head, block('pole','Outfield'), '\\midrule', block('bramka','GK'), '\\bottomrule', '\\end{tabular*}', note)
}

# Compare the four scores on identical three-source lists, separately by role.
rank_table <- function(counts, contrasts) {
  d <- counts %>% filter(source == 'tm_fifa_statsbomb', origin == 'pooled', budget == 20) %>%
    select(role, sample, threshold, k, score, hits) %>%
    pivot_wider(names_from = score, values_from = hits)
  ci <- contrasts %>% filter(reference == 'tm_fifa_statsbomb:scalar', rule == 'tm_fifa_statsbomb:tail') %>%
    select(role, sample, threshold, gain_pp, low_pp, high_pp)
  d <- d %>% left_join(ci, by = c('role', 'sample', 'threshold'), relationship = 'one-to-one') %>%
    arrange(role, sample, threshold)
  stopifnot(!anyNA(d), all(abs(d$gain_pp - 100*(d$tail - d$scalar)/d$k) < 1e-10))
  row <- function(x) paste0(paste(x, collapse = ' & '), ' \\\\')
  span <- function(n, text) paste0('\\multirow[c]{', n, '}{*}{', text, '}')
  number <- function(x) format(x, big.mark = ',', scientific = FALSE, trim = TRUE)
  block <- function(group, label) {
    part <- d %>% filter(role == group)
    rows <- character()
    for (i in seq_len(nrow(part))) {
      v <- part[i, ]
      start <- v$threshold == 0
      if (start && i > 1) rows <- c(rows, '\\cmidrule(l){2-9}')
      h <- c(v$scalar, v$median, v$up, v$tail)
      hits <- number(h)
      hits[h == max(h)] <- paste0('\\textbf{', hits[h == max(h)], '}')
      if (start) hits[4] <- '---'
      delta <- sprintf('$%+.2f$ [$%.2f$, $%.2f$]', v$gain_pp, v$low_pp, v$high_pp)
      rows <- c(rows, row(c(if (i == 1) span(nrow(part), label) else '',
                            if (start) span(3, if (v$sample == 'all') 'All' else 'Covered') else '',
                            if (start) span(3, number(v$k)) else '',
                            if (start) 'Any' else paste0('$\\geq ', v$threshold, '\\%$'), hits, delta)))
    }
    rows
  }
  c('\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}llrlrrrrr@{}}', '\\toprule',
    row(c('Role', 'Leagues', 'Places', 'Rise', 'Scalar $\\uparrow$', 'Median $\\uparrow$',
          '$p_+ \\uparrow$', 'Target $\\uparrow$', '$\\Delta$ precision [95\\% CI] $\\uparrow$')),
    '\\midrule', block('pole', 'Outfield'), '\\midrule', block('bramka', 'GK'),
    '\\bottomrule', '\\end{tabular*}')
}

draw_manuscript_figures <- function(folder) {
  previous <- setwd(folder)
  on.exit(setwd(previous))
  read_plot <- function(name) read.csv(paste0(name, '.csv'), check.names = FALSE)
  ink <- '#182C43'
  blue <- '#15559B'
  orange <- '#B84B00'
  stone <- '#8493A1'
  colours <- c(blue, orange)
  old_theme <- theme_set(theme_minimal(base_size = 8) +
    theme(text = element_text(colour = ink), axis.title = element_text(size = 8),
          axis.text = element_text(size = 7), panel.grid.minor = element_blank(),
          panel.grid.major = element_line(colour = '#E1E7EC', linewidth = .23),
          strip.text = element_text(hjust = 0, face = 'bold', size = 8),
          legend.position = 'bottom', legend.title = element_blank(),
          legend.key.height = grid::unit(2.5, 'mm'), plot.margin = margin(4, 6, 3, 5)))
  on.exit(theme_set(old_theme), add = TRUE)
  role_panels <- function(x) factor(x, c('pole','bramka'), c('(a) Outfield','(b) Goalkeepers'))
  # Both transfer figures use the same photographs and face crops (in PDF points).
  photos <- c(Froholdt = 'froholdt.jpg', Szyma = 'szymanski.jpg', Chevalier = 'chevalier.jpg',
              Diomand = 'diomande.jpg')
  crops <- c(Froholdt = '51 210 289 448', Szyma = '31 169 201 339',
             Chevalier = '216 1298 966 2048', Diomand = '126 520 236 630')
  examples <- c('Froholdt', 'Szyma', 'Chevalier')
  with_faces <- all(file.exists(photos[examples]))

  # Anchor the circle to the label. The data point stays at its original coordinates.
  portrait <- function(lines, player, dx, dy, radius) {
    if (!file.exists(photos[player])) return(lines)
    label <- if (player == 'Diomand') 'Diomand.*[(]4[)]' else player
    i <- grep(label, lines)
    stopifnot(length(i) == 1)
    anchor <- sub('.* at (\\([0-9., ]+\\)) .*', '\\1', lines[i])
    if (player == 'Diomand')
      lines[i] <- sub('{Diomand', '{\\hspace*{42pt}Diomand', lines[i], fixed = TRUE)
    face <- c(sprintf('\\begin{scope}[shift={%s},shift={(%s,%s)}]', anchor, dx, dy),
              sprintf('\\fill[white] (0,0) circle (%spt);', radius + 1),
              sprintf('\\begin{scope}\\clip (0,0) circle (%spt);', radius - .4),
              sprintf('\\node[inner sep=0pt] at (0,0) {\\includegraphics[viewport=%s,clip,width=%spt]{%s}};',
                      crops[player], 2 * radius, photos[player]),
              sprintf('\\end{scope}\\draw[draw=drawColor,line width=.6pt] (0,0) circle (%spt);', radius),
              '\\end{scope}')
    append(lines, face, after = i)
  }

  # All labels pass through TeX. Fixed metadata lets the audit compare rerendered vector PDFs.
  save_tex <- function(p, name, height) {
    path <- paste0(name, '.tex')
    tikzDevice::tikz(path, standAlone = TRUE, width = 5.85, height = height, sanitize = FALSE,
         timestamp = FALSE, engine = 'pdftex')
    print(p)
    dev.off()
    lines <- readLines(path, warn = FALSE)
    if (name == 'scouting-youth')
      lines <- portrait(lines, 'Diomand', 11.6, 2.3, 13)
    if (name == 'fee-scatter')
      lines <- lines %>%
        portrait('Froholdt', -40.5, 2.3, 17.5) %>%
        portrait('Szyma', -43, 2.3, 17.5) %>%
        portrait('Chevalier', 41, 8, 17.5)
    if (name == 'local-shap' && with_faces)
      for (player in examples) lines <- portrait(lines, player, 0, 34, 24)
    writeLines(c('\\pdftrailerid{}', '\\pdfinfoomitdate=1', '\\pdfsuppressptexinfo=15', lines), path)
    status <- system2('pdflatex', c('-interaction=batchmode','-halt-on-error',path), stdout = FALSE)
    if (status != 0L) stop(paste(tail(readLines(paste0(name,'.log')), 18), collapse = '\n'))
  }
  d <- read_plot('source-contrasts') %>% mutate(panel = role_panels(role),
    input = factor(contrast, levels = rev(c('EA','Events','EA | events','Events | EA')),
                   labels = rev(c('EA added to TM','Events added to TM','EA added to TM + events','Events added to TM + EA'))))
  p <- ggplot(d, aes(estimate_EUR/1000, input, colour = panel)) +
    geom_vline(xintercept = 0, colour = stone, linetype = 2) +
    geom_segment(aes(x = lower_EUR/1000, xend = upper_EUR/1000, yend = input), linewidth = .65) +
    geom_point(aes(shape = panel), size = 1.8) + facet_wrap(~panel, scales = 'free_x') +
    scale_x_continuous(breaks = scales::breaks_pretty(4), expand = expansion(mult = .035)) +
    scale_colour_manual(values = colours, guide = 'none') + guides(shape = 'none') +
    labs(x = 'Change in MAE (EUR thousands)', y = NULL)
  save_tex(p,'sources',2.05)
  if (file.exists('horizons.csv')) {
    d <- read_plot('horizons') %>% mutate(panel = role_panels(role),
      set = factor(paste(horizon,sample),c('Six months All','Six months Changed','One year All','One year Changed'),
                   c('6m: all','6m: changed','1y: all','1y: changed')))
    h <- d %>% pivot_longer(ends_with('million'), names_to = 'model', values_to = 'mae') %>%
      mutate(model = if_else(model == 'model_MAE_million','Three sources','Persistence'))
    p <- ggplot(d,aes(set)) + geom_segment(aes(xend = set,y = persistence_MAE_million,yend = model_MAE_million),colour=stone) +
      geom_point(data=h,aes(y=mae,colour=model,shape=model),size=2) + facet_wrap(~panel) +
      scale_colour_manual(values=c('#546574',blue)) + scale_shape_manual(values=c(1,18)) +
      labs(x=NULL,y='MAE (EUR millions)')
    save_tex(p,'horizons',2.40)
  }
  if (file.exists('importance.csv')) {
    importance <- read_plot('importance')
    stopifnot(all(importance$source == 'tm_fifa_statsbomb'), all(importance$model == 'mixture_both'))
    families <- c('Player and club context','Valuation history','Injury history','Club appearances','International career',
                  'EA ratings','Match events','Contract','Public attention')
    d <- importance %>%
      pivot_longer(c(delta_log_mae,mean_abs_shap),names_to='metric',values_to='value') %>%
      mutate(panel=factor(metric,c('delta_log_mae','mean_abs_shap'),c('(a) Permutation loss','(b) Mean absolute SHAP')),
             role=if_else(role=='pole','Outfield','Goalkeepers'), group=factor(group,rev(families)))
    p <- ggplot(d,aes(value,group,colour=role,shape=role)) + geom_vline(xintercept=0,colour=stone) +
      geom_point(position=position_dodge(width=.45),size=1.65) + facet_wrap(~panel,scales='free_x') +
      scale_colour_manual(values=c(Goalkeepers=orange,Outfield=blue)) + labs(x='Log-change units',y=NULL)
    save_tex(p,'importance',2.80)
  }
  if (file.exists('fee-points.csv') && file.exists('local-shap.csv')) {
    d <- read_plot('fee-points') %>% mutate(x=(fee_eur-tm_eur_t)/1e6,y=(forecast-tm_eur_t)/1e6)
    # Crop the display only. All deals remain in the fee-error calculations.
    limits <- c(-12,16)
    stopifnot(all(as.logical(d$in_view) == dplyr::between(d$x,limits[1],limits[2])))
    shown <- d %>% filter(as.logical(in_view))
    cases <- shown %>% filter(!is.na(number)) %>% arrange(number)
    # tikzDevice receives ASCII TeX accents to preserve player names in the vector PDF.
    accents <- c('Á'="\\'{A}", 'ü'='\\"{u}', 'ğ'='\\u{g}', 'ć'="\\'{c}", 'ń'="\\'{n}")
    for (ch in names(accents)) cases$short <- gsub(ch, accents[[ch]], cases$short, fixed=TRUE)
    # The two cases at the same coordinates start their labels on opposite sides.
    offset <- c(.8,2,1.3,1.2,-1.7,1.3,-1.7,-1.1,1.3,-1.35)
    # Reserve space for portraits without moving the observations.
    side <- case_when(grepl('Chevalier', cases$short) ~ 1.4, grepl('Szyma', cases$short) ~ -3.64, TRUE ~ 0)
    p <- ggplot(shown,aes(x,y)) +
      geom_abline(slope=1,intercept=0,colour=orange,linetype=2,linewidth=.45) +
      geom_hline(yintercept=0,colour=stone,linewidth=.35) +
      geom_vline(xintercept=0,colour=stone,linewidth=.35) +
      geom_point(shape=16,colour='#65778A',alpha=.58,size=1.5) +
      geom_point(data=cases,shape=16,colour=blue,size=2.2) +
      ggrepel::geom_label_repel(data=cases,aes(label=short),seed=42,nudge_x=side,nudge_y=offset,
        xlim=c(-10.5,14),ylim=c(-5.3,10.5),max.overlaps=Inf,max.iter=6000,max.time=Inf,
        min.segment.length=0,point.padding=.28,box.padding=.28,label.padding=.13,
        label.size=.1,colour=blue,fill='white',size=2.65,segment.colour=blue,segment.size=.27) +
      scale_x_continuous(breaks=c(-12,-8,-4,0,4,8,12,16)) +
      coord_fixed(xlim=limits+c(-.2,.2),ylim=range(c(shown$y,-5.7,11))+c(-.35,.2),expand=FALSE) +
      labs(x='Reported fee minus origin quotation (EUR millions)',y='Forecast minus origin quotation (EUR millions)')
    save_tex(p,'fee-scatter',3.65)
    d <- read_plot('local-shap') %>% mutate(contribution = contribution_eur/1e6)
    # Path endpoints are the player's reference plus all signed family contributions.
    d <- d %>% mutate(panel = case_when(player=='Victor Froholdt' ~ '(a) V. Froholdt',
       player=='Sebastian Szymański' ~ "(b) S. Szyma\\'nski", TRUE ~ '(c) L. Chevalier')) %>%
      arrange(panel,desc(abs(contribution))) %>% group_by(panel) %>% mutate(
        term=if_else(row_number()<=4,group,'Other families')) %>% group_by(panel,term) %>%
      summarise(v=sum(contribution),ref=first(reference_eur)/1e6,forecast=first(forecast_eur)/1e6,.groups='drop') %>%
      arrange(panel,term=='Other families',desc(abs(v))) %>% group_by(panel) %>%
      mutate(start=ref+cumsum(v)-v, end=start+v, pos=6-row_number()) %>% ungroup()
    short_names <- c('Player and club context'='Player / club','Club appearances'='Appearances','Valuation history'='Valuations','International career'='Int. career','Public attention'='Attention')
    d <- d %>% mutate(label=paste0(coalesce(unname(short_names[term]),term),' ($',sprintf('%+.2f',v),'$)'),
                      direction=if_else(v>=0,'Increase','Decrease'))
    # Stack panels so each price scale and contribution label remains legible at publication width.
    parts <- lapply(split(d,d$panel), function(z) {
      ends <- data.frame(pos=c(6,0), x=c(z$ref[1],z$forecast[1]), label=c('Reference','Forecast'))
      ggplot(z) + geom_segment(aes(x=start,xend=end,y=pos,yend=pos,colour=direction),linewidth=2.7,lineend='butt') +
        geom_segment(aes(x=end,xend=end,y=pos,yend=pos-1),linewidth=.25,linetype=3,colour=stone) +
        geom_point(data=ends,aes(x=x,y=pos),shape=18,size=2.3,colour=ink) +
        geom_text(data=ends,aes(x=x,y=pos,label=sprintf('%.2f',x)),hjust=-.24,size=2.5) +
        scale_y_continuous(breaks=c(ends$pos,z$pos),labels=c(ends$label,z$label),limits=c(-.35,6.45)) +
        scale_x_continuous(expand=expansion(mult=c(.10,.22))) +
        scale_colour_manual(values=c(Increase=blue,Decrease=orange),guide='none') +
        labs(title=z$panel[1],x=NULL,y=NULL) + theme(plot.title=element_text(size=8,face='bold'),
          panel.grid.major.y=element_blank(),axis.text.y=element_text(size=6.6))
    })
    # Use one aligned portrait column for the three players when photos are available.
    if (with_faces) {
      labels <- lapply(names(parts), function(label) {
        ggplot() + annotate('text', x = 0, y = -.61, label = label, size = 2.75,
                            colour = ink, fontface = 'bold') +
          coord_cartesian(xlim = c(-1,1), ylim = c(-1,1), expand = FALSE) + theme_void()
      })
      bars <- lapply(parts, function(p) p + labs(title = NULL))
      p <- patchwork::wrap_plots(c(labels, bars), ncol = 2, byrow = FALSE, widths = c(73, 265))
    } else {
      p <- patchwork::wrap_plots(parts, ncol = 1)
    }
    p <- p + patchwork::plot_annotation(caption = 'EUR millions; each panel has its own horizontal scale.')
    save_tex(p,'local-shap',5.05)
  }
  if (file.exists('calibration.csv')) {
    curve <- read_plot('calibration') %>%
      filter(source == 'tm_fifa_statsbomb') %>%
      mutate(role = factor(role, c('pole','bramka'), c('Outfield','Goalkeepers')),
             panel = factor(direction, c('down','same','up'), c('(a) Decrease','(b) Unchanged','(c) Increase')))
    p <- ggplot(curve, aes(predicted, observed, colour = role, shape = role)) +
      geom_abline(intercept = 0, slope = 1, linewidth = .35, colour = stone, linetype = 2) +
      geom_line(linewidth = .48, alpha = .9) + geom_point(size = 1.5) +
      facet_wrap(~panel, nrow = 1) + scale_colour_manual(values = colours) +
      scale_shape_manual(values = c(16,17)) +
      scale_x_continuous(breaks = c(0,.5,1), labels = c('0','0.5','1'), limits = c(0,1)) +
      scale_y_continuous(breaks = c(0,.25,.5,.75,1), labels = scales::label_number(accuracy = .01, trim = TRUE), limits = c(0,1)) +
      coord_fixed() + theme(panel.spacing.x = grid::unit(4, 'mm')) + labs(x = 'Mean predicted probability', y = 'Observed proportion')
    save_tex(p, 'calibration', 2.68)
  }
  if (file.exists('scouting-counts.csv')) {
    df <- read_plot('scouting-counts')
    writeLines(scouting_table(df), 'scouting.tex')
    if (file.exists('scouting-rankings.csv')) {
      ranks <- rank_table(read_plot('scouting-rankings'), read_plot('scouting-rank-contrasts'))
      writeLines(ranks, 'scouting-rankings.tex')
    }
    rules <- names(scouting_labels)
    titles <- c('Any increase', 'At least 25\\%', 'At least 50\\%')
    panels <- paste0('(', letters[1:6], ') ', rep(c('Outfield', 'GK'), each = 3), ' / ', titles)
    curve <- df %>% filter(origin == 'pooled', band == 'all', rule %in% rules) %>%
      mutate(panel = factor(3 * (role == 'bramka') + match(threshold, c(0,25,50)), 1:6, panels),
             model = factor(rule, rules, unname(scouting_labels)))
    stopifnot(nrow(curve) == 360, all(table(curve$panel, curve$model) == 10),
              !anyDuplicated(curve[c('panel','model','budget')]), all(curve$budget > 0), all(curve$recall > 0 & curve$recall <= 1))
    # Stagger the symbols across budgets so that close rankings remain visible.
    markers <- curve %>% filter(model != 'Random', (budget / 5 - as.integer(model) + 1) %% 5 == 0)
    p <- ggplot(curve, aes(budget, 100*recall, colour = model, linetype = model)) +
      geom_vline(xintercept = 20, linewidth = .3, colour = '#B2C2D0') +
      geom_line(linewidth = .47) +
      geom_point(data = markers, aes(shape = model), size = 1.65, stroke = .45, fill = 'white',
                 show.legend = TRUE, na.rm = TRUE) +
      facet_wrap(~panel, ncol = 3) +
      scale_colour_manual(values = c('#738294','#4A5263','#7D49A2',orange,'#00816B',blue)) +
      scale_linetype_manual(values = c('dotted','longdash','42','solid','22','solid')) +
      scale_shape_manual(values = c(NA, 15, 23, 17, 24, 16), limits = levels(curve$model)) +
      guides(colour = guide_legend(nrow = 2, byrow = TRUE), shape = guide_legend(nrow = 2, byrow = TRUE),
             linetype = guide_legend(nrow = 2, byrow = TRUE)) +
      scale_x_log10(breaks = c(5,10,20,30,50), labels = c('5','10','20','30','50'),
                    expand = expansion(mult = c(.035,.045))) +
      scale_y_log10(limits = c(NA,100), breaks = c(5,10,20,50,100), labels = c('5','10','20','50','100'),
                    expand = expansion(mult = .02)) +
      labs(x = 'Share of players reviewed (\\%)', y = 'Share of qualifying increases found (\\%)') +
      theme(panel.spacing = grid::unit(3.2, 'mm'), strip.text = element_text(size = 7.4),
            legend.text = element_text(size = 7.2), legend.key.width = grid::unit(6, 'mm'))
    save_tex(p, 'scouting-gains', 4.0)
  }
  if (file.exists('youth-shortlist.csv')) {
    df <- read_plot('youth-shortlist') %>%
      mutate(across(c(start, forecast, end), ~ .x / 1e6), score = 100 * score)
    top <- df %>% filter(nzchar(name)) %>%
      mutate(surname = sub('.* ', '', name),
             surname = recode(surname, Diomande = "Diomand\\'e", Kujundzic = "Kujund\\v{z}i\\'c"),
             player = paste0(substr(name, 1, 1), '. ', surname, ' (', years, ')'),
             y = n() + 1 - rank)
    # Label offsets in rank order keep ties legible without moving any observations.
    tags <- top %>%
      mutate(dx = c(2.65, 1.9, 2.1, 4.1, -1.7, 1.5, -1.2, -2.0, -2.1, 2.0),
             label_y = c(.78, .575, 5.8, 1.72, .175, 3.62, 1.14, .075, 5.85, .039),
             label_x = score + dx, align = as.integer(dx < 0))
    heading <- theme(plot.title = element_text(size = 8.5, face = 'bold', hjust = 0),
                     plot.title.position = 'plot')
    prices <- c(.025,.05,.1,.25,.5,1,2,5)
    pool <- ggplot(df, aes(score, start)) +
      annotate('segment', x = 0, xend = 92, y = prices,
               yend = prices, linewidth = .23, colour = '#E1E7EC') +
      geom_point(size = 1, colour = '#A2B0BD', shape = 16) +
      geom_segment(data = tags, aes(xend = label_x - .38 * sign(dx), yend = label_y), colour = '#7896B5', linewidth = .25) +
      geom_point(data = top, colour = blue, size = 1.65) +
      geom_text(data = tags, aes(x = label_x, y = label_y, hjust = align, label = paste0(surname, ' (', rank, ')')),
                size = 2.45, colour = blue) +
      scale_x_continuous(breaks = seq(0, 80, 20), labels = function(x) paste0(x, '\\%'), limits = c(0, 92), expand = expansion(mult = .01)) +
      scale_y_log10(breaks = prices, labels = as.character(prices)) +
      labs(title = '(a) Eligible outfield players', x = 'Estimated probability of a rise of at least 50\\%',
           y = 'Starting valuation (EUR millions)') + heading + theme(panel.grid.major.y = element_blank(), panel.grid.major.x = element_line(colour = '#E9EFF4'))

    # Log positions allow the smallest and largest valuations to share one axis.
    pos <- function(x) 53.5 + 7.7 * log10(x / .05)
    ticks <- c(.05, .2, 1, 5, 20, 50)
    amount <- function(x) if_else(x < .1, sprintf('%.3f', x), sprintf('%.2f', x))
    rows <- ggplot(top, aes(y = y)) +
      annotate('rect', xmin = 0, xmax = 100, ymin = seq(1,9,2) - .5, ymax = seq(1,9,2) + .5,
               fill = '#F1F5F8') +
      annotate('segment', x = pos(ticks), xend = pos(ticks), y = .5, yend = 10.5, colour = '#D3DFE8', linewidth = .19) +
      annotate('text', x = pos(ticks), y = .03, label = as.character(ticks), size = 2.3, colour = ink) +
      annotate('text', x = c(2.9, 4.3, 19.3, 32.4, 51.1, 65, 84.4, 92, 99.6), y = 11.1, size = 2.4, fontface = 'bold',
               label = c('No.', 'Player (age)', 'National team', 'League', 'Prob.', 'EUR millions', 'Start', 'Median', 'Dec.'),
               hjust = c(1, 0, 0, 0, 1, .5, 1, 1, 1), colour = c(rep(ink, 7), blue, orange)) +
      geom_text(aes(x = 2.9, label = rank), hjust = 1, colour = blue, fontface = 'bold', size = 2.45) +
      geom_text(aes(x = 4.3, label = player), hjust = 0, size = 2.4, colour = ink) +
      geom_text(aes(x = 19.3, label = national_team), hjust = 0, size = 2.32, colour = ink) +
      geom_text(aes(x = 32.4, label = league), hjust = 0, size = 2.32, colour = ink) +
      geom_text(aes(x = 51.1, label = paste0(sprintf('%.1f', score), '\\%')), hjust = 1, size = 2.45, colour = blue) +
      geom_segment(aes(x = pos(start), xend = pos(end), yend = y), linewidth = .45, colour = stone) +
      geom_point(aes(x = pos(start)), size = 1.65, shape = 21, colour = ink, fill = 'white', stroke = .45) +
      geom_point(aes(x = pos(forecast)), size = 1.55, shape = 18, colour = blue) +
      geom_point(aes(x = pos(end)), size = 1.0, shape = 16, colour = orange) +
      geom_text(aes(x = 84.4, label = amount(start)), size = 2.45, hjust = 1, colour = ink) +
      geom_text(aes(x = 92, label = amount(forecast)), size = 2.45, hjust = 1, colour = blue) +
      geom_text(aes(x = 99.6, label = paste0(amount(end), if_else(fresh == 0, '$^{*}$', ''))),
                size = 2.45, hjust = 1, colour = orange) +
      coord_cartesian(xlim = c(-1, 100), ylim = c(-.45,11.7), expand = FALSE) +
      labs(title = '(b) Top ten by estimated probability') +
      theme_void(base_size = 8) + heading +
      theme(plot.margin = margin(6, 4, 0, 4), plot.title = element_text(colour = ink))
    save_tex(patchwork::wrap_plots(pool, patchwork::wrap_elements(full = rows), ncol = 1, heights = c(1, 1.15)), 'scouting-youth', 5.35)
  }
  if (file.exists('learning.csv')) {
    d <- read_plot('learning') %>% mutate(panel=role_panels(role))
    best <- d %>% filter(split=='Validation') %>% group_by(panel) %>% slice_min(log_mae,n=1,with_ties=FALSE)
    p <- ggplot(d,aes(epoch,log_mae,colour=split,linetype=split)) +
      geom_vline(data=best,aes(xintercept=epoch),inherit.aes=FALSE,linetype='dotted',colour=ink,linewidth=.35) +
      geom_line(linewidth=.6) +
      geom_point(size=1) + facet_wrap(~panel,scales='free') + scale_colour_manual(values=colours) +
      scale_x_continuous(breaks=scales::breaks_pretty(6)) + labs(x='Completed epoch',y='Mean absolute log error')
    save_tex(p,'learning',2.35)
  }
}

reproduce_comparison <- function(args) {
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
    scout <- list.files(args[1], pattern = '^(scouting-.*|youth-shortlist)[.]csv$', full.names = TRUE)
    if (length(scout)) stopifnot(all(file.copy(scout, folder)))
    if (file.exists('data/diomande.jpg')) stopifnot(file.copy('data/diomande.jpg', folder))
    plot_dir <- file.path(args[1], 'figures_tables')
  }
  dir.create(plot_dir, showWarnings = FALSE, recursive = TRUE)
  # Online-only comparisons belong to the archived study.
  if (!length(args)) {
    extra <- c('model-profiles.csv', 'international-coverage.csv', 'injury-history.csv')
    stopifnot(all(file.copy(file.path(folder, extra), plot_dir, overwrite = TRUE)))
  }
  entries <- read.csv(file.path(folder, 'source-by-entry.csv'))
  scores <- read.csv(file.path(folder, 'primary-scores.csv'))
  # Recover winners from validation alone and check each scored configuration.
  val <- read.csv(file.path(folder, 'primary-validation.csv')) %>%
    group_by(role, source) %>% slice_min(val, n = 1, with_ties = FALSE) %>% ungroup()
  matches <- scores %>% filter(source != 'persistence') %>%
    inner_join(val, by = c('role', 'source', 'model', 'mask'), suffix = c('_test','_validation'))
  stopifnot(nrow(matches) == 8, all(abs(matches$val_test - matches$val_validation) < 1e-12))
  if (file.exists(file.path(folder, 'probability-scores.csv'))) {
    read_result <- function(name) read.csv(file.path(folder, paste0(name, '.csv')))
    prob <- read_result('probability-scores') %>%
      inner_join(matches, by = c('role','source','model','n'), suffix = c('', '_table'))
    stopifnot(nrow(prob) == 8, all(abs(prob$skill - (1 - prob$brier / prob$prior_brier)) < 1e-10),
              all(abs(prob$mae_eur - prob$mae_eur_table) < 1e-5))
    cal <- read_result('calibration') %>% group_by(role, source, direction) %>%
      summarise(n = sum(n), .groups = 'drop') %>% left_join(prob, by = c('role','source'))
    stopifnot(nrow(cal) == 24, all(cal$n.x == cal$n.y))
    seeds <- read_result('seed-scores') %>% group_by(role, source) %>%
      summarise(runs = n_distinct(seed), mean_mae = mean(mae_eur), sd_mae = sd(mae_eur),
                min_mae = min(mae_eur), max_mae = max(mae_eur), .groups = 'drop')
    dates <- read_result('rolling-scores') %>% group_by(role, source, model) %>%
      summarise(origins = n_distinct(origin), mae = weighted.mean(mae_eur, n),
                bounded = weighted.mean(bounded_mae, n), .groups = 'drop')
    cross <- read_result('entry-probability') %>% filter(role == 'pole', origin == 'pooled')
    stopifnot(nrow(seeds) == 8, all(seeds$runs == 10), nrow(dates) == 16, all(dates$origins == 6),
              nrow(cross) == 1, abs(cross$carry_threshold - cross$fresh_gain / (cross$fresh_gain - cross$carried_gain)) < 1e-10)
    # Reconstruct the pooled primary comparison from the paired seed-42 fits.
    checks <- read_result('test-contrasts') %>% filter(origin == 'pooled')
    fits <- read_result('test-bounds') %>%
      filter(source %in% c('tm_fifa', 'tm_fifa_statsbomb')) %>%
      select(role, setting, n, source, mae_eur) %>% pivot_wider(names_from = source, values_from = mae_eur) %>%
      inner_join(checks, by = c('role', 'setting', 'n'))
    stopifnot(nrow(fits) == 4, all(abs(fits$tm_fifa - fits$base_mae) < 1e-5),
              all(abs(fits$tm_fifa_statsbomb - fits$full_mae) < 1e-5),
              all(abs(fits$gain_pct - 100 * (1 - fits$full_mae / fits$base_mae)) < 1e-8))
    write.csv(checks, file.path(plot_dir, 'test-contrasts.csv'), row.names = FALSE)
    write.csv(seeds, file.path(plot_dir, 'seed_summary.csv'), row.names = FALSE)
    write.csv(dates, file.path(plot_dir, 'rolling_summary.csv'), row.names = FALSE)
    write.csv(read_result('probability-scores'), file.path(plot_dir, 'probability_scores.csv'), row.names = FALSE)
  }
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
  value_path <- file.path(if (length(args)) args[1] else folder, 'value-sensitivity.csv')
  if (file.exists(value_path)) {
    value_groups <- read.csv(value_path)
    totals <- value_groups %>% filter(band == 'all') %>% arrange(role)
    pooled <- comparison %>% arrange(role)
    stopifnot(nrow(value_groups) == 6L, identical(totals$role, pooled$role),
              all(totals$n == pooled$observations),
              isTRUE(all.equal(totals$gain_pct, pooled$gain_pct, tolerance = 1e-9)))
    write.csv(value_groups, file.path(plot_dir, 'value-sensitivity.csv'), row.names = FALSE)
  }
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
  draw_manuscript_figures(folder)
  if (file.exists(file.path(folder, 'scouting.tex'))) {
    files <- list.files(folder, pattern = '^scouting(-[a-z-]+)?[.](tex|csv)$', full.names = TRUE)
    stopifnot(all(file.copy(files, plot_dir, overwrite = TRUE)))
  }
  pdfs <- list.files(folder, pattern = '[.]pdf$', full.names = TRUE)
  stopifnot(length(pdfs) > 0, all(file.copy(pdfs, plot_dir, overwrite = TRUE)))
  message('Tables and figures written to ', plot_dir)
}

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
if (length(args) == 2L && args[1] == '--manuscript-plots') {
  draw_manuscript_figures(args[2])
} else {
  reproduce_comparison(args)
}
