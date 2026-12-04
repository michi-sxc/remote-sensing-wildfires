# s1 uses bife bias correction and not exact clogit.

here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])))
source(file.path(here, "common.R"))
source(file.path(here, "h3h4.R"))

suppressPackageStartupMessages({
  library(metafor)
  library(bife)
})

TERMS <- c("moderate", "high", "moderate_after", "high_after", "log_rich")

# S1: bias-corrected FE logit
clogit_fit <- function(d, outcome, group = "fp") {
  f <- as.formula(paste0(outcome, " ~ moderate + high + moderate_after + high_after + log_rich | ", group))
  m <- bife(f, data = d)
  coef(bias_corr(m))[TERMS]
}

s1 <- function(B = 500) {
  c <- read_checklists()
  set.seed(2026)

  for (outcome in c("open", "canopy")) {
    d <- copy(c)
    d[, nuniq := uniqueN(get(outcome)), by = fp]
    d <- d[nuniq > 1]

    t0 <- Sys.time()
    est <- clogit_fit(d, outcome)
    cat(sprintf("%s: point fit %.1f s\n", outcome, as.numeric(difftime(Sys.time(), t0, units = "secs"))))

    cells <- unique(d$cell)
    idx <- split(seq_len(nrow(d)), d$cell)
    bs <- matrix(NA_real_, nrow = B, ncol = length(TERMS), dimnames = list(NULL, TERMS))
    for (b in seq_len(B)) {
      pick <- sample(cells, length(cells), replace = TRUE)
      db <- rbindlist(lapply(seq_along(pick), function(k) {
        x <- d[idx[[pick[k]]]]
        x[, copy_id := k]
        x
      }))
      db[, grp := paste(fp, copy_id, sep = "_")]
      db <- db[, .SD[uniqueN(get(outcome)) > 1], by = grp]
      bs[b, ] <- tryCatch(clogit_fit(db, outcome, "grp"), error = function(e) {
        if (b == 1) cat("S1 bootstrap error:", conditionMessage(e), "\n")
        rep(NA_real_, length(TERMS))
      })
    }

    failed <- sum(!complete.cases(bs))
    ci <- apply(bs, 2, quantile, probs = c(0.025, 0.975), na.rm = TRUE)
    cat(sprintf("\nS1 %s: checklists %d, fire-periods %d, cells %d, draws %d (failed %d)\n",
                outcome, nrow(d), uniqueN(d$fp), length(cells), B, failed))
    for (k in TERMS) {
      cat(sprintf("   %-15s %s\n", k, fmt_ci(est[k], ci[1, k], ci[2, k])))
    }
    k <- "high_after"
    sign <- if (outcome == "open") 1 else -1
    holds <- sign * est[k] > 0 && (if (sign > 0) ci[1, k] > 0 else ci[2, k] < 0)
    cat(sprintf("   -> high x after %s (odds x%.2f, 95%% x%.2f to x%.2f)\n",
                if (holds) "HOLDS" else "DOES NOT HOLD",
                exp(est[k]), exp(ci[1, k]), exp(ci[2, k])))
  }
}

# S2: precision-weighted H4
deltas_with_var <- function(rows, props, keys) {
  keys_chr <- as.character(keys)
  acc <- vector("list", length(props))
  names(acc) <- names(props)

  for (i in seq_len(nrow(rows))) {
    fid <- rows$fire_id[i]
    p <- props[[fid]]
    if (is.null(p)) next
    when <- if (rows$year[i] < as.integer(p$year)) "b" else "a"
    where <- c(inside = "in", buf10 = "ring", buf2 = "ring")[rows$geom[i]]
    sgn <- c(inside = 1, buf10 = 1, buf2 = -1)[rows$geom[i]]
    if (is.na(where)) next

    a <- acc[[fid]]
    if (is.null(a)) a <- new.env(parent = emptyenv())
    add <- function(nm, v) {
      old <- get0(nm, envir = a, ifnotfound = 0)
      assign(nm, old + v, envir = a)
    }
    add(paste(where, when, "all", sep = "_"), sgn * rows$all[i])
    sp <- rows$species[[i]]
    if (length(sp)) {
      for (k in keys_chr) {
        v <- sp[[k]]
        if (!is.null(v) && v != 0) add(paste(where, when, k, sep = "_"), sgn * v)
      }
    }
    acc[[fid]] <- a
  }

  fids <- names(acc)[!vapply(acc, is.null, logical(1))]
  D <- matrix(NA_real_, nrow = length(fids), ncol = length(keys_chr), dimnames = list(fids, keys_chr))
  V <- matrix(NA_real_, nrow = length(fids), ncol = length(keys_chr), dimnames = list(fids, keys_chr))
  for (i in seq_along(fids)) {
    a <- acc[[fids[i]]]
    g <- function(q) as.numeric(get0(q, envir = a, ifnotfound = 0))
    for (j in seq_along(keys_chr)) {
      k <- keys_chr[j]
      s <- c(in_b = g(paste("in", "b", k, sep = "_")),
             in_a = g(paste("in", "a", k, sep = "_")),
             ring_b = g(paste("ring", "b", k, sep = "_")),
             ring_a = g(paste("ring", "a", k, sep = "_")))
      if (s["in_b"] < 5 || s["ring_b"] < 5) next
      allq <- c(in_b = g("in_b_all"), in_a = g("in_a_all"),
                ring_b = g("ring_b_all"), ring_a = g("ring_a_all"))
      ls <- log((s + 0.5) / (allq - s + 0.5))
      D[i, j] <- (ls["in_a"] - ls["in_b"]) - (ls["ring_a"] - ls["ring_b"])
      V[i, j] <- sum(1 / (s + 0.5) + 1 / (allq - s + 0.5))
    }
  }
  Dt <- as.data.table(D); Dt[, fire_id := rownames(D)]
  setcolorder(Dt, c("fire_id", setdiff(names(Dt), "fire_id")))
  Vt <- as.data.table(V); Vt[, fire_id := rownames(V)]
  setcolorder(Vt, c("fire_id", setdiff(names(Vt), "fire_id")))
  list(D = Dt, V = Vt)
}

re_mean <- function(y, v) {
  w <- 1 / v
  ybar <- sum(w * y) / sum(w)
  q <- sum(w * (y - ybar)^2)
  tau2 <- if (length(y) > 1) max(0, (q - (length(y) - 1)) / (sum(w) - sum(w^2) / sum(w))) else 0
  ws <- 1 / (v + tau2)
  c(mu = sum(ws * y) / sum(ws), se = sqrt(1 / sum(ws)))
}

meta_slope <- function(mu, se, x) {
  X <- cbind(1, x)
  W <- diag(1 / se^2)
  P <- solve(t(X) %*% W %*% X)
  b <- P %*% t(X) %*% W %*% mu
  qe <- sum((mu - X %*% b)^2 / se^2)
  trw <- sum(diag(W)) - sum(diag(W %*% X %*% P %*% t(X) %*% W))
  tau2 <- max(0, (qe - (length(mu) - 2)) / trw)
  W2 <- diag(1 / (se^2 + tau2))
  b2 <- solve(t(X) %*% W2 %*% X) %*% t(X) %*% W2 %*% mu
  c(slope = b2[2], tau2 = tau2)
}

species_means <- function(D, V, species) {
  out <- lapply(species, function(k) {
    ok <- !is.na(D[[k]]) & !is.na(V[[k]])
    if (sum(ok) < 2) return(NULL)
    r <- re_mean(D[[k]][ok], V[[k]][ok])
    data.table(sp_key = k, mu = r["mu"], se = r["se"], fires = sum(ok))
  })
  rbindlist(out)
}

s2 <- function(B = 2000) {
  props <- read_fires()
  rows <- h4_counts()
  excl <- as.character(c(OPEN, CANOPY, WOOD, WATER))
  keys <- setdiff(names(species_names()), excl)

  dv <- deltas_with_var(rows, props, keys)
  D <- dv$D; V <- dv$V
  t <- traits(keys)
  core <- h4_core(D, keys)
  sp <- core$species

  x <- t$Habitat.Density[match(sp, t$sp_key)]
  ok_x <- !is.na(x)
  sp <- sp[ok_x]; x <- x[ok_x]
  sm <- species_means(D, V, sp)
  x <- x[match(sm$sp_key, sp)]
  ms <- meta_slope(sm$mu, sm$se, x)

  cells <- vapply(D$fire_id, function(f) cell_of(props[[f]]$latitude, props[[f]]$longitude), character(1))
  uc <- unique(cells); idx <- split(seq_along(cells), cells)
  set.seed(2026)
  bs <- numeric(B)
  for (b in seq_len(B)) {
    pick <- unlist(idx[sample(uc, length(uc), replace = TRUE)], use.names = FALSE)
    m <- species_means(D[pick], V[pick], sp)
    xs <- x[match(m$sp_key, sp)]
    bs[b] <- meta_slope(m$mu, m$se, xs)["slope"]
  }
  ci <- pct_ci(bs)
  rho <- spearman(sm$mu, x)

  cat(sprintf("S2: species %d, fires %d; between-species tau^2 %.4f\n", nrow(sm), nrow(D), ms["tau2"]))
  cat(sprintf("   weighted slope of species response on Habitat.Density (1 dense - 3 open): %s\n",
              fmt_ci(ms["slope"], ci[1], ci[2])))
  cat(sprintf("   Spearman of random-effects means vs density %+.3f (H4 used medians: +0.398)\n", rho))
  med <- tapply(sm$mu, x, median)
  cat("   species means by density class: ", paste(sprintf("%s: %+.3f", names(med), as.numeric(med)), collapse = ", "), "\n", sep = "")
  cat(sprintf("   -> %s\n", if (ms["slope"] > 0 && ci[1] > 0) "HOLDS" else "DOES NOT HOLD"))

  out <- dir_out("fire_h3h4")
  s <- data.table(sp_key = sm$sp_key, name = t$name[match(sm$sp_key, t$sp_key)],
                  re_mean = sm$mu, se = sm$se, density = x,
                  median_H4 = core$resp[match(sm$sp_key, sp)])
  fwrite(s, file.path(out, "s2_species.csv"))
}

# S3: Holm correction
s3 <- function() {
  tests <- data.table(
    test = c("H1 open", "H1 canopy", "H2 open", "H2 canopy", "H3 open", "H3 canopy", "H4"),
    est = c(0.342, -0.239, 0.422, -0.244, 1.032, -0.459, 0.398),
    lo = c(0.186, -0.518, 0.155, -0.547, 0.616, -0.676, 0.122),
    hi = c(0.573, -0.092, 0.646, 0.123, 1.448, -0.243, 0.466),
    source = c("CONFIRMATION_RESULTS.md", "CONFIRMATION_RESULTS.md", "review_checks.py h2fixed",
               "review_checks.py h2fixed", "H3H4_RESULTS.md", "H3H4_RESULTS.md", "H3H4_RESULTS.md")
  )
  extra <- data.table(test = "time-deepening (canopy, yrs 3-5 minus 1-2)", est = 0.134,
                      lo = -0.025, hi = 0.264, source = "CONFIRMATION_RESULTS.md")

  for (fam in list(tests, rbind(tests, extra))) {
    r <- copy(fam)
    r[, p := 2 * pnorm(-abs(est / ((hi - lo) / 3.92)))]
    setorder(r, p)
    m <- nrow(r)
    r[, p_holm := cummax(pmin(1, (m - .I + 1) * p))]
    r[, significant_holm := p_holm < 0.05]
    cat(sprintf("\nS3, family of %d tests (p from estimate and 95%% interval, normal approximation):\n", m))
    print(r[, .(test, est, lo, hi, p, p_holm, significant_holm)], row.names = FALSE, digits = 4)
  }
}

# S4: odds ratios & predicted probs
s4 <- function() {
  cat("S4 odds ratios (exp of log-odds effects):\n")
  rows <- data.table(
    name = c("H1 open-country share, inside vs ring, after vs before", "H1 canopy share",
             "H3 open-country at high severity after fire", "H3 canopy at high severity after fire"),
    est = c(0.342, -0.239, 1.032, -0.459), lo = c(0.186, -0.518, 0.616, -0.676),
    hi = c(0.573, -0.092, 1.448, -0.243)
  )
  for (i in seq_len(nrow(rows))) {
    cat(sprintf("   %s: x%.2f (95%% x%.2f to x%.2f), %+.0f%% odds\n", rows$name[i],
                exp(rows$est[i]), exp(rows$lo[i]), exp(rows$hi[i]), 100 * (exp(rows$est[i]) - 1)))
  }

  c <- read_checklists()
  for (outcome in c("open", "canopy")) {
    d <- copy(c)
    d[, nuniq := uniqueN(get(outcome)), by = fp]
    d <- d[nuniq > 1]
    m <- glm(as.formula(paste0(outcome, " ~ 0 + factor(fp) + moderate + high + moderate_after + high_after + log_rich")),
             data = d, family = binomial, control = glm.control(maxit = 100, epsilon = 1e-10))
    b <- coef(m)
    groups <- names(b)[grepl("_after$", names(b)) & grepl("^factor\\(fp\\)", names(b))]
    lr <- log(median(d$richness))
    ph <- plogis(b[groups] + b["high"] + b["high_after"] + b["log_rich"] * lr)
    pl <- plogis(b[groups] + b["log_rich"] * lr)
    cat(sprintf("   H3 %s: after the fire, at median richness (%d species), a checklist holds at least one %s species with probability %.2f at high-severity and %.2f at low-severity locations (mean over %d fire-periods)\n",
                outcome, median(d$richness), outcome, mean(ph), mean(pl), length(groups)))
  }
}

# S6: 2012-2019 vs 2020-2022 severity
s6 <- function() {
  r <- fread(file.path(PROC, "fire_h3h4", "s6_fire_severity.csv"))
  cat("S6 severity by fire set (median [IQR] across fires):\n")
  for (col in c("area_ha", "high_share", "median_rdnbr", "aw_patch_ha")) {
    g <- lapply(c("pilot", "confirm"), function(s) r[set == s][[col]])
    names(g) <- c("pilot", "confirm")
    q <- lapply(g, quantile, probs = c(0.25, 0.5, 0.75), na.rm = TRUE)
    p <- wilcox.test(g$pilot, g$confirm, exact = FALSE)$p.value
    cat(sprintf("   %-13s pilot (2012-2019, %d) %.3g [%.3g-%.3g] | confirmation (2020-2022, %d) %.3g [%.3g-%.3g] | Mann-Whitney p %.3g\n",
                col, length(g$pilot), q$pilot[2], q$pilot[1], q$pilot[3],
                length(g$confirm), q$confirm[2], q$confirm[1], q$confirm[3], p))
  }
}

if (sys.nframe() == 0L) {
  args <- commandArgs(TRUE)
  if (!length(args)) stop("usage: r2_stats.R s1|s2|s3|s4|s6")
  switch(args[1],
         s1 = s1(),
         s2 = s2(),
         s3 = s3(),
         s4 = s4(),
         s6 = s6(),
         stop("unknown command: ", args[1]))
}
