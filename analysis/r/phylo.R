# PGLS check on H4 using the saved Open Tree of Life subtree (h4_tree.json).

here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])))
source(file.path(here, "common.R"))
source(file.path(here, "h3h4.R"))

suppressPackageStartupMessages(library(ape))

read_h4 <- function() {
  s <- fread(file.path(PROC, "fire_h3h4", "h4_species.csv"))
  if ("Unnamed: 0" %in% names(s)) setnames(s, "Unnamed: 0", "sp_key")
  if ("V1" %in% names(s)) setnames(s, "V1", "sp_key")
  s
}

# Grafen branch lengths (rho = 1) from topology, is actually compatible with previuos py version
grafen_vcv <- function(newick, labels) {
  tr <- read.tree(text = newick)
  keep <- tr$tip.label[tr$tip.label %in% names(labels)]
  tr <- drop.tip(tr, setdiff(tr$tip.label, keep))
  n <- length(tr$tip.label)
  maxn <- n + tr$Nnode
  h <- numeric(maxn)
  pp <- prop.part(tr)
  for (i in seq_along(pp)) {
    node <- n + i
    k <- sum(tr$tip.label[pp[[i]]] %in% names(labels))
    h[node] <- (k - 1) / (n - 1)
  }
  root_h <- h[n + 1]
  C <- matrix(0, n, n, dimnames = list(tr$tip.label, tr$tip.label))
  for (i in seq_len(n)) {
    C[i, i] <- root_h
    if (i < n) for (j in (i + 1):n) {
      a <- getMRCA(tr, c(tr$tip.label[i], tr$tip.label[j]))
      C[i, j] <- C[j, i] <- root_h - h[a]
    }
  }
  list(names = unname(labels[tr$tip.label]), C = C / root_h)
}

pgls_fit <- function(y, X, C, lam = NULL) {
  n <- nrow(X); p <- ncol(X); I <- diag(n)
  fit <- function(l) {
    V <- l * C + (1 - l) * I
    Vi <- tryCatch(solve(V), error = function(e) NULL)
    if (is.null(Vi)) return(NULL)
    XtVi <- t(X) %*% Vi
    b <- tryCatch(solve(XtVi %*% X, XtVi %*% y), error = function(e) NULL)
    if (is.null(b)) return(NULL)
    r <- y - X %*% b
    rvir <- as.numeric(t(r) %*% Vi %*% r)
    s2 <- rvir / n
    ll <- -0.5 * (n * log(2 * pi * s2) + determinant(V, logarithm = TRUE)$modulus + n)
    cov <- rvir / (n - p) * solve(XtVi %*% X)
    list(ll = ll, b = b, se = sqrt(diag(cov)))
  }
  grid <- if (is.null(lam)) seq(0, 1, 0.01) else lam
  vals <- lapply(grid, fit)
  ok <- !vapply(vals, is.null, logical(1))
  if (!any(ok)) stop("PGLS: no valid covariance matrix on the lambda grid")
  i <- which.max(vapply(vals[ok], `[[`, numeric(1), "ll"))
  v <- vals[ok][[i]]
  list(lam = grid[ok][i], b = v$b, se = v$se, df = n - p, ll = v$ll)
}

test <- function() {
  s <- read_h4()
  tr <- fromJSON(file.path(PROC, "fire_h3h4", "h4_tree.json"), simplifyVector = TRUE)
  gv <- grafen_vcv(tr$newick, tr$labels)
  names <- gv$names; Cm <- gv$C

  t <- traits(s$sp_key)
  s[, avonet := t$avonet[match(sp_key, t$sp_key)]]
  s[, family := t$Family2[match(sp_key, t$sp_key)]]
  s[, order := t$Order2[match(sp_key, t$sp_key)]]
  d <- s[match(names, avonet)]
  keep <- !is.na(d$density)
  d <- d[keep]
  Cm <- Cm[keep, keep, drop = FALSE]

  share <- length(names) / tr$n_species
  cat(sprintf("species in tree %d of %d (%.0f%%); families %d, orders %d\n",
              length(names), tr$n_species, 100 * share, uniqueN(d$family), uniqueN(d$order)))

  y <- as.numeric(d$response)
  X <- cbind(1, as.numeric(d$density))
  fit <- pgls_fit(y, X, Cm)
  tq <- qt(0.975, fit$df)
  lo <- fit$b[2] - tq * fit$se[2]
  hi <- fit$b[2] + tq * fit$se[2]
  pval <- 2 * pt(-abs(fit$b[2] / fit$se[2]), fit$df)
  primary <- if (share >= 0.9) "PGLS (Pagel's lambda)" else "PGLS reported; family model primary (under 90% matched)"
  cat(sprintf("\n%s: lambda %.2f; slope per density class %s, p %.4f -> %s phylogenetic control\n",
              primary, fit$lam, fmt_ci(fit$b[2], lo, hi), pval,
              if (lo > 0) "SURVIVES" else "DOES NOT SURVIVE"))

  b1 <- pgls_fit(y, X, Cm, lam = 1)
  cat(sprintf("Brownian (lambda = 1): slope %s\n", fmt_ci(b1$b[2], b1$b[2] - qt(0.975, b1$df) * b1$se[2], b1$b[2] + qt(0.975, b1$df) * b1$se[2])))
  b0 <- pgls_fit(y, X, Cm, lam = 0)
  cat(sprintf("no phylogeny (lambda = 0, ordinary least squares): slope %s\n", fmt_ci(b0$b[2], b0$b[2] - qt(0.975, b0$df) * b0$se[2], b0$b[2] + qt(0.975, b0$df) * b0$se[2])))

  ls <- pgls_fit(y, matrix(1, length(y), 1), Cm)
  cat(sprintf("phylogenetic signal of the response alone: lambda %.2f\n", ls$lam))

  fam_n <- d[, .N, by = family]
  f <- d[family %in% fam_n[N >= 2]$family]
  m <- lm(response ~ density + factor(family), data = f)
  ci <- confint(m)["density", ]
  cat(sprintf("within-family slope (family fixed effects; %d families, %d species): %s\n",
              uniqueN(f$family), nrow(f), fmt_ci(coef(m)["density"], ci[1], ci[2])))
  cat("species per density class in the tree: ",
      paste(sprintf("%s: %d", names(table(d$density)), as.integer(table(d$density))), collapse = ", "), "\n", sep = "")
}

if (sys.nframe() == 0L) {
  args <- commandArgs(TRUE)
  if (!length(args)) stop("usage: phylo.R test")
  switch(args[1], test = test(), stop("unknown command: ", args[1]))
}
