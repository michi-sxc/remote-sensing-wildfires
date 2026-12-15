# does burn severity actually improve checklist AUC. WIP: Appendix A.2 still missing.
# `selftest` or `run`.
# DeepSeek helped debug this. trust the tests, not me.

here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])))
source(file.path(here, "common.R"))

DRAWS <- 2000

# checklists with valid severity and |pre NBR| >= 0.05
read_predict <- function() {
  c <- fread(file.path(PROC, "fire_h3h4", "checklists.csv"))
  c <- c[richness >= 1]
  p <- fread(file.path(PROC, "fire_h3h4", "checklist_prenbr.csv"))
  c <- merge(c, p, by = c("fire_id", "event"), all.x = TRUE, sort = FALSE)
  c <- c[abs(pre) >= 0.05 & !is.na(sev) & sev != ""]
  c[, since := year - fire_year]
  c[, log_rich := log(as.numeric(richness))]
  c[]
}

logit_share <- function(k, n) log((k + 0.5) / (n - k + 0.5))

# design matrix. test fires keep the training reference levels for years-since
design <- function(d, severity, share, since_levels = NULL) {
  X <- list(const = rep(1, nrow(d)), log_rich = d$log_rich)
  sv <- if (is.null(since_levels)) sort(unique(d$since))[-1] else since_levels
  for (s in sv) X[[paste0("since_", s)]] <- as.numeric(d$since == s)
  if (!is.null(share)) X$share <- share
  if (severity) {
    X$moderate <- as.numeric(d$sev == "moderate")
    X$high <- as.numeric(d$sev == "high")
  }
  as.data.frame(X, check.names = FALSE)
}

# line test columns up with the training design, missing ones become 0
align_cols <- function(Xte, cols) {
  out <- matrix(0, nrow(Xte), length(cols), dimnames = list(NULL, cols))
  keep <- intersect(cols, names(Xte))
  if (length(keep)) out[, keep] <- as.matrix(Xte[, keep, drop = FALSE])
  out
}

fit_predict <- function(train, test, outcome, severity, share_train, share_test) {
  sv <- sort(unique(train$since))[-1]
  Xtr <- design(train, severity, share_train, since_levels = sv)
  Xte <- design(test, severity, share_test, since_levels = sv)
  Xte <- align_cols(Xte, names(Xtr))
  m <- glm.fit(x = as.matrix(Xtr), y = as.numeric(train[[outcome]]),
               family = binomial(), control = glm.control(maxit = 100))
  plogis(drop(Xte %*% m$coefficients))
}

# Mann-Whitney AUC, matches sklearn. the ~0.0001 gap vs python is ties on identical covariates
# that float rounding splits differently in statsmodels
auc_binary <- function(y, p) {
  r <- rank(p, ties.method = "average")
  n1 <- sum(y == 1); n0 <- sum(y == 0)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

logloss <- function(y, p) {
  p <- pmin(pmax(p, 1e-15), 1 - 1e-15)
  -mean(y * log(p) + (1 - y) * log(1 - p))
}

# leave-one-fire-out predictions
leave_one_fire_out <- function(c, outcome, when, use_share) {
  d <- copy(c[period == when])
  s_tr <- NULL; s_te <- NULL; share_of <- NULL; share_mean <- NA_real_

  if (use_share) {
    pre <- c[period == "before", .(s = sum(get(outcome)), n = .N), by = fire_id]
    pre[, share := logit_share(s, n)]
    share_mean <- mean(pre$share)
    share_of <- setNames(pre$share, pre$fire_id)
  }

  d[, `:=`(p_base = NA_real_, p_full = NA_real_)]
  for (fid in unique(d$fire_id)) {
    tr <- d[fire_id != fid]
    te <- d[fire_id == fid]
    if (use_share) {
      s_tr <- unname(share_of[tr$fire_id])
      s_tr[is.na(s_tr)] <- share_mean
      v <- unname(share_of[fid])
      if (is.na(v)) v <- mean(pre[fire_id != fid]$share)
      s_te <- rep(v, nrow(te))
    }
    d[fire_id == fid, p_base := fit_predict(tr, te, outcome, FALSE, s_tr, s_te)]
    d[fire_id == fid, p_full := fit_predict(tr, te, outcome, TRUE, s_tr, s_te)]
  }
  d[]
}

per_fire <- function(d, outcome) {
  rows <- list()
  for (fid in unique(d$fire_id)) {
    g <- d[fire_id == fid]
    k <- sum(g[[outcome]])
    if (nrow(g) >= 10 && k >= 3 && nrow(g) - k >= 3) {
      rows[[fid]] <- data.table(fire_id = fid, cell = g$cell[1], n = nrow(g),
                                auc_base = auc_binary(g[[outcome]], g$p_base),
                                auc_full = auc_binary(g[[outcome]], g$p_full))
    }
  }
  r <- rbindlist(rows)
  r[, gain := auc_full - auc_base]
  setorder(r, fire_id)
  r[]
}

# 1-deg cell cluster bootstrap
boot_mean <- function(d, col, draws = DRAWS) {
  cells <- unique(d$cell)
  by <- split(d[[col]], factor(d$cell, levels = cells))
  bs <- numeric(draws)
  for (b in seq_len(draws)) {
    pick <- sample(cells, length(cells), replace = TRUE)
    bs[b] <- mean(unlist(by[pick], use.names = FALSE))
  }
  c(mean = mean(d[[col]]), pct_ci(bs))
}

size_word <- function(g) {
  if (g < 0.02) "negligible" else if (g <= 0.05) "small" else "substantial"
}

analyse <- function(c, outcome, label = outcome, placebo = TRUE) {
  after <- leave_one_fire_out(c, outcome, "after", use_share = TRUE)
  fa <- per_fire(after, outcome)
  bm <- boot_mean(fa, "gain")
  res <- list(outcome = label, fires = nrow(fa), checklists = sum(fa$n),
              gain = bm[["mean"]], lo = bm[2], hi = bm[3],
              auc_base = mean(fa$auc_base), auc_full = mean(fa$auc_full))

  ok <- after[!is.na(p_base) & !is.na(p_full)]
  y <- as.numeric(ok[[outcome]])
  res$pooled_auc_base <- auc_binary(y, ok$p_base)
  res$pooled_auc_full <- auc_binary(y, ok$p_full)
  res$logloss_skill <- 1 - logloss(y, ok$p_full) / logloss(y, ok$p_base)

  cat(sprintf(paste0("%s: eligible fires %d (%d after-fire checklists); mean within-fire AUC baseline ",
                     "%.3f, full %.3f; gain %+.4f (95%% %+.4f to %+.4f) -> %s (%s)\n"),
              label, res$fires, res$checklists, res$auc_base, res$auc_full,
              res$gain, res$lo, res$hi,
              if (res$lo > 0) "PREDICTIVE VALUE" else "no predictive value shown",
              size_word(res$gain)))
  cat(sprintf("   pooled out-of-fold AUC %.3f -> %.3f; log-loss skill %+.4f\n",
              res$pooled_auc_base, res$pooled_auc_full, res$logloss_skill))

  if (placebo) {
    before <- leave_one_fire_out(c, outcome, "before", use_share = FALSE)
    fb <- per_fire(before, outcome)
    both <- merge(fa[, .(fire_id, cell, gain)],
                  fb[, .(fire_id, gain_before = gain)], by = "fire_id")
    both[, diff := gain - gain_before]
    mb <- boot_mean(fb, "gain")
    md <- boot_mean(both, "diff")
    res$placebo_fires <- nrow(fb)
    res$placebo_gain <- mb[["mean"]]; res$placebo_lo <- mb[2]; res$placebo_hi <- mb[3]
    res$both_fires <- nrow(both)
    res$diff <- md[["mean"]]; res$diff_lo <- md[2]; res$diff_hi <- md[3]
    cat(sprintf("   placebo (before-fire checklists, future severity): fires %d, gain %+.4f (95%% %+.4f to %+.4f)\n",
                res$placebo_fires, res$placebo_gain, res$placebo_lo, res$placebo_hi))
    cat(sprintf("   after minus before, fires eligible in both (%d): %+.4f (95%% %+.4f to %+.4f) -> %s\n",
                res$both_fires, res$diff, res$diff_lo, res$diff_hi,
                if (res$diff_lo > 0) "from the fire" else "not shown to come from the fire"))
  }
  list(res = res, per_fire = fa)
}

py_bool <- function(x) if (isTRUE(x)) "True" else "False"

selftest <- function() {
  set.seed(2026)
  c <- read_predict()
  fires <- unique(c$fire_id)
  level <- setNames(rnorm(length(fires), -1, 0.7), fires)
  verdicts <- logical(0)
  for (beta in c(1.0, 0.0)) {
    eta <- level[c$fire_id] + 0.5 * c$log_rich +
      beta * as.numeric(c$sev == "high") + beta / 3 * as.numeric(c$sev == "moderate")
    d <- copy(c)
    d[, synth := rbinom(.N, 1, plogis(eta))]
    a <- analyse(d, "synth", label = sprintf("self-test beta %.1f", beta), placebo = FALSE)
    res <- a$res
    verdicts <- c(verdicts, if (beta != 0) res$lo > 0 else (res$lo <= 0 && res$hi >= 0 && abs(res$gain) < 0.01))
  }
  ok <- all(verdicts)
  cat(sprintf("self-test: beta 1.0 interval above 0 %s; beta 0 interval covers 0 and |mean| < 0.01 %s -> %s\n",
              py_bool(verdicts[1]), py_bool(verdicts[2]), if (ok) "PASS" else "FAIL"))
}

run <- function() {
  set.seed(2026)
  out <- dir_out("fire_predict")
  c <- read_predict()
  cat(sprintf("checklists %d (after %d, before %d), fires %d\n",
              nrow(c), sum(c$period == "after"), sum(c$period == "before"),
              uniqueN(c$fire_id)))
  res <- list()
  for (outcome in c("open", "canopy")) {
    a <- analyse(c, outcome)
    fwrite(a$per_fire, file.path(out, sprintf("per_fire_%s.csv", outcome)))
    res[[length(res) + 1L]] <- a$res
  }
  writeLines(toJSON(res, auto_unbox = TRUE, digits = NA, pretty = TRUE),
             file.path(out, "results.json"))
}

if (sys.nframe() == 0L) {
  args <- commandArgs(TRUE)
  if (!length(args)) stop("usage: predict.R selftest|run")
  switch(args[1],
         selftest = selftest(),
         run = run(),
         stop("unknown command: ", args[1]))
}
