# helpers + shared paths for the other R files. source it at the top.
# reads the frozen tables in data/processed/ and writes only to data/processed_R/, never the old ones.

.script_path <- function() {
  a <- commandArgs(FALSE)
  f <- grep("^--file=", a, value = TRUE)
  if (length(f)) sub("^--file=", "", f[1]) else NA_character_
}

.find_root <- function(start) {
  p <- normalizePath(start, mustWork = FALSE)
  for (i in seq_len(8)) {
    if (dir.exists(file.path(p, "data", "processed")) &&
        dir.exists(file.path(p, "analysis"))) return(p)
    q <- dirname(p)
    if (identical(q, p)) break
    p <- q
  }
  normalizePath(getwd())
}

SCRIPT <- .script_path()
ROOT <- .find_root(if (is.na(SCRIPT)) getwd() else dirname(SCRIPT))
LIB <- file.path(ROOT, ".Rlib")
if (dir.exists(LIB)) .libPaths(c(LIB, .libPaths()))

PROC <- file.path(ROOT, "data", "processed")
OUTR <- file.path(ROOT, "data", "processed_R")

suppressPackageStartupMessages({
  library(data.table)
  library(jsonlite)
})

`%||%` <- function(a, b) {
  if (is.null(a) || length(a) == 0 || (length(a) == 1 && is.na(a))) b else a
}

dir_out <- function(...) {
  p <- file.path(OUTR, ...)
  dir.create(p, recursive = TRUE, showWarnings = FALSE)
  p
}

fmt <- function(x, d = 3) sprintf(paste0("%+.", d, "f"), x)
fmt_ci <- function(est, lo, hi, d = 3) {
  sprintf(paste0("%+.", d, "f (95%% %+.", d, "f to %+.", d, "f)"), est, lo, hi)
}

cell_of <- function(lat, lon) paste(floor(lat), floor(lon), sep = "_")

# H3 checklists
read_checklists <- function() {
  c <- fread(file.path(PROC, "fire_h3h4", "checklists.csv"))
  c <- c[richness >= 1 & sev %chin% c("low", "moderate", "high")]
  h3_terms(c)
}

h3_terms <- function(d) {
  d <- copy(d)
  d[, `:=`(
    after = as.numeric(period == "after"),
    moderate = as.numeric(sev == "moderate"),
    high = as.numeric(sev == "high"),
    log_rich = log(richness),
    fp = paste(fire_id, period, sep = "_")
  )]
  d[, `:=`(moderate_after = moderate * after, high_after = high * after)]
  d[]
}

# cluster-robust vcov, same as statsmodels' cov_type='cluster'
cluster_vcov <- function(m, cluster, df_correction = TRUE) {
  X <- model.matrix(m)
  mu <- fitted(m)
  w <- mu * (1 - mu)
  bread <- solve(crossprod(X, X * w))
  scores <- X * (m$y - mu)
  agg <- rowsum(scores, cluster)
  G <- nrow(agg); N <- nrow(X); K <- ncol(X)
  V <- bread %*% crossprod(agg) %*% bread
  if (df_correction) V <- V * (G / (G - 1)) * ((N - 1) / (N - K))
  V
}

# H3 logit, fire-period FEs and 1-deg clustered SEs
fit3 <- function(d, outcome, df_correction = TRUE) {
  d <- h3_terms(d)
  d[, nuniq := uniqueN(get(outcome)), by = fp]
  d <- d[nuniq > 1]
  f <- as.formula(paste0(
    outcome, " ~ 0 + factor(fp) + moderate + high + moderate_after + high_after + log_rich"
  ))
  m <- glm(f, data = d, family = binomial,
           control = glm.control(maxit = 100, epsilon = 1e-10))
  V <- cluster_vcov(m, d$cell, df_correction)
  b <- coef(m); se <- sqrt(diag(V))
  co <- data.table(term = names(b), est = as.numeric(b), se = as.numeric(se))
  co[, `:=`(lo = est - 1.96 * se, hi = est + 1.96 * se)]
  list(coef = co, model = m, n = nrow(d), fires = uniqueN(d$fire_id),
       fp = uniqueN(d$fp), cells = uniqueN(d$cell))
}

terms3 <- c("high_after", "moderate_after", "high", "moderate", "log_rich")

print_fit3 <- function(fit, outcome, label = "H3") {
  cat(sprintf("\n%s %s: checklists %d, fires %d\n", label, outcome, fit$n, fit$fires))
  co <- fit$coef[match(terms3, term)]
  for (i in seq_len(nrow(co))) {
    cat(sprintf("   %-15s %s\n", co$term[i], fmt_ci(co$est[i], co$lo[i], co$hi[i])))
  }
  invisible(co)
}

pct_ci <- function(x, probs = c(0.025, 0.975)) {
  unname(quantile(x, probs, na.rm = TRUE, type = 7))
}

spearman <- function(x, y) cor(x, y, method = "spearman", use = "complete.obs")
