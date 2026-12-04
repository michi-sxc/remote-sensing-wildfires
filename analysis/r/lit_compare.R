# Compares my eBird species responses with the Fontaine & Kennedy (2012) field meta-analysis.
# Uses the saved crosswalk.csv so it doesn't hit GBIF. Pass run, test, posthoc or selftest.
# late addition, still needs further refinement (WIP)

here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])))
source(file.path(here, "common.R"))
source(file.path(here, "h3h4.R"))

LIT <- file.path(ROOT, "data", "raw", "literature", "fontaine_kennedy_2012")
H3H4 <- file.path(PROC, "fire_h3h4")
OUT <- file.path(OUTR, "fire_lit")
TREATMENTS <- c("high", "lowmod", "thin", "thin_burn")   # Appendix C columns
FOCAL <- c(setNames(rep("open", length(OPEN)), as.character(OPEN)),
           setNames(rep("canopy", length(CANOPY)), as.character(CANOPY)),
           setNames(rep("woodpecker", length(WOOD)), as.character(WOOD)))
BY_HAND <- c("Cordilleran Flycatcher" = "Empidonax difficilis",
             "Common Yellowthroat" = "Geothlypis trichas")
LEFT_OUT <- c("Winter Wren" = "Troglodytes pacificus")   # sensitivity only
SEED <- 20160; DRAWS <- 2000; GATE <- 20

# minimal HTML parsing for the Appendix C tables
unescape_html <- function(x) {
  x <- gsub("&nbsp;", " ", x, fixed = TRUE)
  x <- gsub("&lt;", "<", x, fixed = TRUE)
  x <- gsub("&gt;", ">", x, fixed = TRUE)
  x <- gsub("&quot;", "\"", x, fixed = TRUE)
  x <- gsub("&apos;", "'", x, fixed = TRUE)
  x <- gsub("&amp;", "&", x, fixed = TRUE)
  x
}

table_rows <- function(path) {
  raw <- paste(readLines(path, encoding = "UTF-8", warn = FALSE), collapse = "\n")
  trs <- regmatches(raw, gregexpr("(?is)<tr[^>]*>(.*?)</tr>", raw, perl = TRUE))[[1]]
  lapply(trs, function(tr) {
    tds <- regmatches(tr, gregexpr("(?is)<td[^>]*>(.*?)</td>", tr, perl = TRUE))[[1]]
    lapply(tds, function(td) {
      txt <- gsub("<[^>]+>", " ", td)
      txt <- unescape_html(txt)
      txt <- gsub("[[:space:]]+", " ", txt)
      list(text = trimws(txt), bold = grepl("(?i)<(b|strong)[[:space:]>]", td, perl = TRUE))
    })
  })
}

is_upper <- function(x) grepl("[[:upper:]]", x) && !grepl("[[:lower:]]", x)

bird_rows <- function(path, width) {
  out <- list(); section <- NA_character_
  for (r in table_rows(path)) {
    texts <- vapply(r, `[[`, character(1), "text")
    texts <- texts[nzchar(texts)]
    if (length(texts) == 1 && is_upper(texts)) {
      section <- texts
    } else if (!is.na(section) && section == "BIRDS" && length(r) == width && nzchar(r[[1]]$text)) {
      out[[length(out) + 1]] <- r
    }
  }
  out
}

NUM <- "(-?[0-9]+(?:\\.[0-9]+)?)"
CELL <- paste0(NUM, "\\s*\\(\\s*", NUM, "\\s*,\\s*", NUM, "\\s*\\)\\s*([0-9]+)")

effect_rows <- function() {
  rows <- list()
  for (r in bird_rows(file.path(LIT, "appendix-C.htm"), 5)) {
    for (k in seq_along(TREATMENTS)) {
      cell <- r[[k + 1]]
      if (!nzchar(cell$text)) next
      txt <- gsub("\u2212", "-", cell$text, fixed = TRUE) 
      txt <- gsub("\u2013", "-", txt, fixed = TRUE)       
      g <- regmatches(txt, regexec(CELL, txt, perl = TRUE))[[1]]
      if (!length(g)) {
        stop(sprintf("unreadable cell for %s / %s: '%s'", r[[1]]$text, TREATMENTS[k], cell$text))
      }
      rows[[length(rows) + 1]] <- data.table(common = r[[1]]$text, treatment = TREATMENTS[k],
                                             effect = as.numeric(g[2]), lo = as.numeric(g[3]),
                                             hi = as.numeric(g[4]), studies = as.integer(g[5]),
                                             bold = cell$bold)
    }
  }
  rbindlist(rows)
}

our_names <- function() {
  n <- fread(file.path(PROC, "fire_confirm", "species_names.csv"))
  setnames(n, c("sp_key", "name"))
  setNames(n$name, as.character(n$sp_key))
}

# Spearman bootstrap (skip constant draws)
spearman_ci <- function(x, y, draws = DRAWS) {
  rho <- spearman(x, y)
  n <- length(x)
  bs <- numeric(0)
  for (b in seq_len(draws)) {
    i <- sample.int(n, n, replace = TRUE)
    xi <- x[i]; yi <- y[i]
    if (diff(range(xi)) > 0 && diff(range(yi)) > 0) bs <- c(bs, spearman(xi, yi))
  }
  q <- pct_ci(bs)
  c(rho = rho, lo = q[1], hi = q[2])
}

wilson <- function(k, n, z = 1.96) {
  p <- k / n
  centre <- (p + z * z / (2 * n)) / (1 + z * z / n)
  half <- z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
  c(p = p, lo = centre - half, hi = centre + half)
}

py_dict <- function(x) {
  paste0("{", paste(sprintf("'%s': %d", names(x), as.integer(x)), collapse = ", "), "}")
}

# Appendix C into a clean CSV (sanity-checking bold flags against CIs) - DeepSeeked
extract <- function() {
  dir.create(OUT, recursive = TRUE, showWarnings = FALSE)
  fk <- effect_rows()
  by_t <- fk[, .N, by = treatment][order(-N)]
  cat(sprintf("cells read: %d (%s); species %d\n", nrow(fk), py_dict(setNames(by_t$N, by_t$treatment)),
              uniqueN(fk$common)))

  misaligned <- character(0); section <- NA_character_
  for (r in table_rows(file.path(LIT, "appendix-C.htm"))) {
    texts <- vapply(r, `[[`, character(1), "text")
    texts <- texts[nzchar(texts)]
    if (length(texts) == 1 && is_upper(texts)) {
      section <- texts
    } else if (!is.na(section) && section == "BIRDS" && length(r) && nzchar(r[[1]]$text) && length(r) != 5) {
      misaligned <- c(misaligned, r[[1]]$text)
    }
  }

  excl0 <- fk$lo > 0 | fk$hi < 0
  rounding <- fk$bold & !excl0 & (fk$lo == 0 | fk$hi == 0)   # printed bold even though bound rounded to 0.00
  unbolded <- !fk$bold & excl0                               # missed bold formatting in source table
  other <- (excl0 != fk$bold) & !rounding & !unbolded
  cat(sprintf(paste0("reading check (amended, see plan): bird rows with other than 5 cells %d; bold with a bound ",
                     "printed as 0.00 %d; not bold in the source although the interval excludes 0 %d; unexplained %d\n"),
              length(misaligned), sum(rounding), sum(unbolded), sum(other)))
  if (length(misaligned) || any(other)) {
    cat("READING CHECK FAILS:", paste(misaligned, collapse = ", "),
        paste(sprintf("%s/%s", fk$common[other], fk$treatment[other]), collapse = ", "), "\n")
    stop("reading check fails")
  }

  cw <- fread(file.path(PROC, "fire_lit", "crosswalk.csv"))
  nm <- our_names()
  key_of_name <- setNames(names(nm), unname(nm))
  fk[, our_key := vapply(common, our_key_of, character(1), cw = cw, key_of_name = key_of_name,
                         sensitivity = FALSE)]
  fk[, our_key_sensitivity := vapply(common, our_key_of, character(1), cw = cw, key_of_name = key_of_name,
                                     sensitivity = TRUE)]
  fwrite(fk, file.path(OUT, "fk2012_birds.csv"))
  cat(sprintf("rows with one of our species: %d (sensitivity mapping %d)\n",
              sum(!is.na(fk$our_key)), sum(!is.na(fk$our_key_sensitivity))))
  invisible(fk)
}

# manual fixes for a few 2012 names that differ from GBIF
our_key_of <- function(common, cw, key_of_name, sensitivity = FALSE) {
  if (common %in% names(BY_HAND)) return(unname(key_of_name[BY_HAND[[common]]]))
  if (common %in% names(LEFT_OUT)) {
    if (!sensitivity) return(NA_character_)
    return(unname(key_of_name[LEFT_OUT[[common]]]))
  }
  idx <- match(common, cw$common)
  if (is.na(idx)) return(NA_character_)
  if (!isTRUE(cw$ours[idx])) return(NA_character_)
  as.character(as.integer(cw$gbif_key[idx]))
}

# high vs low severity species deltas (for C2)
severity_deltas <- function() {
  cl <- fread(file.path(H3H4, "checklists.csv"))
  cl <- merge(cl, fread(file.path(H3H4, "checklist_prenbr.csv")),
              by = c("fire_id", "event"), all.x = TRUE, sort = FALSE)
  cl <- cl[abs(pre) >= 0.05 & !is.na(sev) & sev %chin% c("high", "low")]

  r <- as.data.table(stream_in(file(file.path(H3H4, "records.jsonl")), simplifyDataFrame = TRUE, verbose = FALSE))
  r <- r[!is.na(event)]
  r <- merge(r, cl[, .(fire_id, event, sev, period)], by = c("fire_id", "event"))
  r[, sp := as.character(as.integer(sp))]

  total <- r[, .N, by = .(fire_id, sev, period)]
  sp <- r[, .N, by = .(sp, fire_id, sev, period)]

    cnt <- dcast(sp, sp + fire_id ~ sev + period, value.var = "N", fill = 0)
  for (k in c("high_before", "high_after", "low_before", "low_after")) {
    if (!k %in% names(cnt)) cnt[, (k) := 0L]
  }
  tot <- dcast(total, fire_id ~ sev + period, value.var = "N", fill = 0)
  for (k in c("high_before", "high_after", "low_before", "low_after")) {
    if (!k %in% names(tot)) tot[, (k) := 0L]
  }
  cnt <- merge(cnt, tot, by = "fire_id", suffixes = c("", "_tot"))

  cnt <- cnt[high_before >= 5 & low_before >= 5]
  ls <- function(s, n) log((s + 0.5) / (n - s + 0.5))
  cnt[, delta := (ls(high_after, high_after_tot) - ls(high_before, high_before_tot)) -
                 (ls(low_after, low_after_tot) - ls(low_before, low_before_tot))]

  out <- dcast(cnt, fire_id ~ sp, value.var = "delta")
  out[]
}

responses <- function() {
  dir.create(OUT, recursive = TRUE, showWarnings = FALSE)
  props <- read_fires()
  nm <- our_names()
  keys <- as.character(as.integer(names(nm)[!as.integer(names(nm)) %in% WATER]))

  D <- species_deltas(h4_counts(), props, keys)
  per <- h4_core(D, keys)
  h4 <- fread(file.path(H3H4, "h4_species.csv"))
  setnames(h4, c("sp_key", "name", "response", "fires", "density", "habitat"))
  h4[, sp_key := as.character(sp_key)]

  nonfocal <- per$resp[!names(per$resp) %in% names(FOCAL)]
  same <- setequal(names(nonfocal), h4$sp_key) &&
    isTRUE(all.equal(unname(nonfocal[match(h4$sp_key, names(nonfocal))]), h4$response, tolerance = 1e-8))
  cat(sprintf("perimeter responses: %d species (%d non-focal); acceptance check against h4_species.csv: %s\n",
              length(per$resp), length(nonfocal), if (same) "identical" else "DIFFERS"))
  if (!same) stop("perimeter responses differ from h4_species.csv")

  S <- severity_deltas()
  sev <- h4_core(S, setdiff(names(S), "fire_id"))
  cat(sprintf("severity responses: %d species with at least 8 fires; fires contributing %d\n",
              length(sev$resp), S[, sum(rowSums(!is.na(.SD)) > 0), .SDcols = setdiff(names(S), "fire_id")]))

  all_keys <- unique(c(names(per$resp), names(sev$resp)))
  all_keys <- all_keys[order(as.integer(all_keys))]
  out <- data.table(sp_key = all_keys, name = unname(nm[all_keys]))
  out[, `:=`(perimeter = per$resp[match(sp_key, names(per$resp))],
             perimeter_fires = per$n[match(sp_key, names(per$resp))],
             severity = sev$resp[match(sp_key, names(sev$resp))],
             severity_fires = sev$n[match(sp_key, names(sev$resp))])]
  out[, focal := unname(FOCAL[match(sp_key, names(FOCAL))])]
  out[is.na(focal), focal := ""]
  df <- as.data.frame(out)
  names(df)[1] <- ""
  fwrite(df, file.path(OUT, "responses.csv"))
  invisible(out)
}

joined <- function(fk, resp, treat, column, key = "our_key", focal = FALSE) {
  f <- fk[treatment == treat & !is.na(get(key))]
  d <- merge(f, resp[, .(sp_key, resp_value = get(column), focal, name)],
             by.x = key, by.y = "sp_key", sort = FALSE)
  setnames(d, "resp_value", column)
  d <- d[!is.na(get(column))]
  d[, focal := ifelse(is.na(focal), "", focal)]
  if (!focal) d <- d[focal == ""]
  d[]
}

read_lit <- function(name) {
  p <- file.path(OUT, name)
  if (file.exists(p)) return(fread(p))
  q <- file.path(PROC, "fire_lit", name)
  if (file.exists(q)) {
    cat(sprintf("(reading the frozen %s from data/processed; run extract and responses to rebuild it)\n", name))
    return(fread(q))
  }
  stop(sprintf("%s is missing: run lit_compare.R extract and responses first", name))
}

test <- function() {
  set.seed(SEED)
  fk <- read_lit("fk2012_birds.csv")
  fk[, our_key := as.character(our_key)]
  fk[, our_key_sensitivity := as.character(our_key_sensitivity)]
  resp <- read_lit("responses.csv")
  setnames(resp, 1, "sp_key")
  resp[, sp_key := as.character(sp_key)]
  resp[, focal := ifelse(is.na(focal), "", focal)]

  corr <- function(label, d, column, rule = TRUE) {
    if (nrow(d) < GATE && rule) {
      cat(sprintf("%s: %d species, below the gate of %d -> INCONCLUSIVE\n", label, nrow(d), GATE))
      return(NULL)
    }
    ci <- spearman_ci(d$effect, d[[column]])
    verdict <- if (!rule) "no rule" else if (ci[["lo"]] > 0) "PASS" else "FAIL"
    cat(sprintf("%s: species %d; Spearman %+.3f (95%% %+.3f to %+.3f) -> %s\n",
                label, nrow(d), ci[["rho"]], ci[["lo"]], ci[["hi"]], verdict))
    ci[["lo"]] > 0
  }

  cat("Control (direction): median of open-country minus canopy focal species\n")
  hi_all <- joined(fk, resp, "high", "perimeter", focal = TRUE)
  fk_open <- median(hi_all[focal == "open"]$effect)
  fk_can <- median(hi_all[focal == "canopy"]$effect)
  our_open <- median(resp[focal == "open"]$perimeter, na.rm = TRUE)
  our_can <- median(resp[focal == "canopy"]$perimeter, na.rm = TRUE)
  cat(sprintf("   meta-analysis high severity: open %+.2f (%d species), canopy %+.2f (%d)\n",
              fk_open, sum(hi_all$focal == "open"), fk_can, sum(hi_all$focal == "canopy")))
  cat(sprintf("   ours, perimeter: open %+.3f (%d), canopy %+.3f (%d)\n",
              our_open, sum(resp$focal == "open" & !is.na(resp$perimeter)),
              our_can, sum(resp$focal == "canopy" & !is.na(resp$perimeter))))
  control <- fk_open > fk_can && our_open > our_can
  cat(sprintf("   -> %s\n", if (control) "PASS" else "FAILS: C1 and C2 inconclusive"))

  cat("\n")
  d1 <- joined(fk, resp, "high", "perimeter")
  c1 <- corr("C1 perimeter response vs high-severity effect (non-focal)", d1, "perimeter")
  d2 <- joined(fk, resp, "high", "severity")
  c2 <- corr("C2 severity response vs high-severity effect (non-focal)", d2, "severity")
  strong <- d1[lo > 0 | hi < 0]
  agree <- sum(sign(strong$effect) == sign(strong$perimeter))
  if (nrow(strong)) {
    w <- wilson(agree, nrow(strong))
    cat(sprintf("S1 sign agreement where the meta-analysis interval excludes 0: %d/%d = %.2f (95%% %.2f to %.2f) -> %s\n",
                agree, nrow(strong), w[["p"]], w[["lo"]], w[["hi"]],
                if (w[["lo"]] > 0.5) "PASS" else "FAIL"))
  }
  if (!control) cat("   (control failed: C1 and C2 are inconclusive whatever the numbers above)\n")

  cat("\nWithout a rule:\n")
  corr("   low/moderate-severity effect vs perimeter response (non-focal)",
       joined(fk, resp, "lowmod", "perimeter"), "perimeter", rule = FALSE)
  corr("   C1 with focal species", hi_all, "perimeter", rule = FALSE)
  corr("   C2 with focal species", joined(fk, resp, "high", "severity", focal = TRUE), "severity", rule = FALSE)
  corr("   C1, effects from at least 3 studies", d1[d1$studies >= 3], "perimeter", rule = FALSE)
  corr("   C1, Winter Wren as Pacific Wren",
       joined(fk, resp, "high", "perimeter", key = "our_key_sensitivity"), "perimeter", rule = FALSE)
  hl <- merge(joined(fk, resp, "high", "severity"),
              fk[treatment == "lowmod", .(common, effect_lowmod = effect)], by = "common")
  hl[, effect := effect - effect_lowmod]
  corr("   C2 vs meta-analysis high minus low/moderate", hl, "severity", rule = FALSE)

  setcolorder(hi_all, c("common", "treatment", "effect", "lo", "hi", "studies", "bold",
                        "our_key", "our_key_sensitivity", "perimeter", "focal", "name"))
  fwrite(hi_all, file.path(OUT, "c1_species.csv"))
  jb <- function(x) if (is.null(x) || length(x) != 1 || is.na(x)) "null" else if (isTRUE(x)) "true" else "false"
  writeLines(sprintf('{"control": %s, "c1": %s, "c2": %s}', jb(control), jb(c1), jb(c2)),
             file.path(OUT, "verdicts.json"))
  invisible(NULL)
}

# post-hoc checks (same-species C1 vs C2, partial corr)
posthoc <- function() {
  set.seed(SEED + 1)
  fk <- read_lit("fk2012_birds.csv")
  fk[, our_key := as.character(our_key)]
  resp <- read_lit("responses.csv")
  setnames(resp, 1, "sp_key")
  resp[, sp_key := as.character(sp_key)]
  resp[, focal := ifelse(is.na(focal), "", focal)]

  d1 <- joined(fk, resp, "high", "perimeter")
  d2 <- joined(fk, resp, "high", "severity")
  same <- merge(d1[our_key %in% d2$our_key, .(our_key, effect, perimeter)],
                d2[, .(our_key, severity)], by = "our_key")
  x <- same$effect; a <- same$perimeter; b <- same$severity
  diffs <- numeric(DRAWS)
  for (i in seq_len(DRAWS)) {
    j <- sample.int(length(x), length(x), replace = TRUE)
    diffs[i] <- spearman(x[j], b[j]) - spearman(x[j], a[j])
  }
  q <- pct_ci(diffs)
  cat(sprintf(paste0("Same %d species: C1 Spearman %+.3f, C2 %+.3f; C2 minus C1 %+.3f (95%% %+.3f to ",
                     "%+.3f); perimeter vs severity response %+.3f\n"),
              nrow(same), spearman(x, a), spearman(x, b), spearman(x, b) - spearman(x, a),
              q[1], q[2], spearman(a, b)))

  partial <- function(d, column) {
    tt <- traits(d$our_key)
    t <- tt$Habitat.Density
    ok <- !is.na(t)
    X <- cbind(1, model.matrix(~ factor(as.integer(t[ok])))[, -1, drop = FALSE])
    res <- function(v, Xm = X) qr.resid(qr(Xm), v)
    vx <- d$effect[ok]
    vy <- d[[column]][ok]
    ex <- rank(vx)
    ey <- rank(vy)
    r <- cor(res(ex), res(ey))
    bs <- numeric(0)
    for (i in seq_len(DRAWS)) {
      j <- sample.int(sum(ok), sum(ok), replace = TRUE)
      Xi <- X[j, , drop = FALSE]
      if (qr(Xi)$rank < ncol(X)) next
      bs <- c(bs, cor(res(rank(vx[j]), Xi), res(rank(vy[j]), Xi)))
    }
    qb <- pct_ci(bs)
    cat(sprintf(paste0("   %s: species %d; rank correlation within habitat-density classes %+.3f ",
                       "(95%% %+.3f to %+.3f); habitat density vs meta-analysis effect %+.3f\n"),
                column, sum(ok), r, qb[1], qb[2], spearman(t[ok], ex)))
  }
  cat("Agreement beyond habitat openness (AVONET Habitat.Density as classes, ranks residualised):\n")
  partial(d1, "perimeter")
  partial(d2, "severity")

  cat("\nTranscription spot-check, 10 random rows (parsed | raw table text):\n")
  br <- bird_rows(file.path(LIT, "appendix-C.htm"), 5)
  raw <- setNames(vapply(br, function(r) {
    paste(vapply(r[-1], function(z) if (nzchar(z$text)) z$text else "-", character(1)), collapse = " | ")
  }, character(1)), vapply(br, function(r) r[[1]]$text, character(1)))
  for (common in sample(sort(unique(fk$common)), 10)) {
    idx <- fk$common == common
    g <- fk[idx]
    setkey(g, treatment)
    parsed <- vapply(TREATMENTS, function(tr) {
      if (!tr %in% g$treatment) return("-")
      k <- g[g$treatment == tr, ][1]
      sprintf("%g (%g,%g) %d", k$effect, k$lo, k$hi, k$studies)
    }, character(1))
    cat(sprintf("   %s\n      parsed: %s\n      table:  %s\n", common,
                paste(parsed, collapse = " | "), raw[[common]]))
  }
}

selftest <- function() {
  set.seed(1)
  hits <- c(`0.5` = 0L, `0` = 0L)
  for (rho in c(0.5, 0.0)) {
    for (i in seq_len(200)) {
      x <- rnorm(45)
      y <- rho * x + sqrt(1 - rho^2) * rnorm(45)
      hits[as.character(rho)] <- hits[as.character(rho)] + (spearman_ci(x, y, draws = 300)[["lo"]] > 0)
    }
  }
  cat(sprintf("self-test: interval above 0 in %.0f%% of runs with rho 0.5 (expect most), %.1f%% with rho 0 (expect about 2.5%%)\n",
              hits[["0.5"]] / 2, hits[["0"]] / 2))
  w <- wilson(15, 20)
  cat(sprintf("Wilson 15/20: %.2f (%.3f to %.3f); reference 0.531 to 0.888\n", w[["p"]], w[["lo"]], w[["hi"]]))
}

if (sys.nframe() == 0L) {
  args <- commandArgs(TRUE)
  if (!length(args)) stop("usage: lit_compare.R selftest|extract|responses|test|posthoc|run")
  switch(args[1],
         selftest = selftest(),
         extract = extract(),
         responses = responses(),
         test = test(),
         posthoc = posthoc(),
         run = { extract(); responses(); test() },
         stop("unknown command: ", args[1]))
}
