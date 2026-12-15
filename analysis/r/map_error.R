# map accuracy, SIMEX and some other stats
# reads plot_classes.csv + the .npz rasters python wrote. commands: accuracy, simex, boot, area, report.

.this_dir <- function() {
  cand <- character(0)
  a <- commandArgs(FALSE)
  f <- grep("^--file=", a, value = TRUE)
  if (length(f)) cand <- c(cand, dirname(normalizePath(sub("^--file=", "", f[1]))))
  for (i in seq_len(sys.nframe())) {  # sourcing this shouldn't run the CLI
    of <- sys.frame(i)$ofile
    if (!is.null(of)) cand <- c(cand, dirname(normalizePath(of)))
  }
  cand <- c(cand, getwd())
  for (d in cand) if (file.exists(file.path(d, "common.R"))) return(d)
  cand[1]
}
here <- .this_dir()
source(file.path(here, "common.R"))

LABELS <- c("low", "moderate", "high")
OUTCOMES <- c("open", "canopy")
FRACTIONAL <- c(0.5, 1.0, 1.5, 2.0)
INTEGER <- c(1.0, 2.0, 3.0)
H3_THR <- c(316, 640)  # H3 thresholds, RdNBR x1000

# confusion matrices + accuracy
plot_frames <- function() {
  p <- file.path(PROC, "fire_maperr", "plot_classes.csv")
  if (!file.exists(p)) {
    stop("missing frozen plot_classes.csv; build it once with analysis/py/severity.py accuracy")
  }
  fread(p)
}

picotte_matrix <- function() {
  d <- plot_frames()
  d[product == "h3" & plots == "picotte"]
}

confusion <- function(f) {
  m <- table(factor(f$map, levels = 0:2), factor(f$field, levels = 0:2))
  m <- matrix(as.integer(m), 3, 3)
  dimnames(m) <- list(LABELS, LABELS)
  m
}

scores <- function(cm) {
  p <- cm / sum(cm)
  ua <- diag(cm) / rowSums(cm)
  pa <- diag(cm) / colSums(cm)
  oa <- sum(diag(p))
  quantity <- 0.5 * sum(abs(rowSums(p) - colSums(p)))
  out <- c(oa, ua, pa, quantity, (1 - oa) - quantity)
  names(out) <- c("overall", "UA low", "UA moderate", "UA high",
                  "PA low", "PA moderate", "PA high", "quantity dis.", "allocation dis.")
  out
}

error_matrix <- function(f) {
  cm <- confusion(f)
  sweep(cm, 2, colSums(cm), "/")
}

accuracy <- function() {
  d <- plot_frames()
  set.seed(7001)
  rows <- list()
  groups <- unique(d[, .(product, plots)])
  setorder(groups, product, plots)
  for (g in seq_len(nrow(groups))) {
    product <- groups$product[g]; which <- groups$plots[g]
    f <- d[product == groups$product[g] & plots == groups$plots[g]]
    cm <- confusion(f)
    point <- scores(cm)
    fires <- unique(f$fire)
    by_fire <- split(seq_len(nrow(f)), f$fire)
    bs <- matrix(NA_real_, 2000, length(point))
    for (b in seq_len(2000)) {
      idx <- unlist(by_fire[sample(length(fires), length(fires), replace = TRUE)], use.names = FALSE)
      bs[b, ] <- scores(confusion(f[idx]))
    }
    lo <- apply(bs, 2, quantile, probs = 0.025, na.rm = TRUE, type = 7)
    hi <- apply(bs, 2, quantile, probs = 0.975, na.rm = TRUE, type = 7)

    cat(sprintf("\n%s product on %s plots: %d plots, %d fires\n", product, which, nrow(f), length(fires)))
    cat("   confusion matrix (rows map low/moderate/high, columns field low/moderate/high):\n")
    for (i in 1:3) cat(sprintf("      %-9s%s\n", LABELS[i], paste(sprintf("%6d", cm[i, ]), collapse = "")))
    for (j in seq_along(point)) {
      cat(sprintf("   %-16s %.3f (95%% %.3f to %.3f)\n", names(point)[j], point[j], lo[j], hi[j]))
      rows[[length(rows) + 1L]] <- data.table(product = product, plots = which, score = names(point)[j],
                                              value = as.numeric(point[j]), lo = as.numeric(lo[j]),
                                              hi = as.numeric(hi[j]))
    }
    cat("   error matrix P(map | field), columns sum to 1:\n")
    em <- error_matrix(f)
    for (i in 1:3) cat(sprintf("      %-9s%s\n", LABELS[i], paste(sprintf("%6.3f", em[i, ]), collapse = "")))
  }
  out <- dir_out("fire_maperr")
  fwrite(rbindlist(rows), file.path(out, "accuracy.csv"))
  invisible(rbindlist(rows))
}

# tiny npy/npz reader, so the affine transform and the rasters come straight out of python's files

.npy_read <- function(con) {
  magic <- readBin(con, "raw", 6)
  if (!identical(as.integer(magic), c(147L, 78L, 85L, 77L, 80L, 89L))) stop("not a .npy stream")
  ver <- readBin(con, "integer", 2, size = 1, signed = FALSE)
  hl <- if (ver[1] == 1L) readBin(con, "integer", 1, size = 2, signed = FALSE, endian = "little") else
    readBin(con, "integer", 1, size = 4, signed = FALSE, endian = "little")
  hdr <- rawToChar(readBin(con, "raw", hl))
  descr <- sub("^.*'descr': *'([^']+)'.*$", "\\1", hdr)
  shp <- sub("^.*'shape': *[(]([^)]*)[)].*$", "\\1", hdr)
  dims <- if (nzchar(gsub(" ", "", shp))) as.integer(strsplit(gsub(" ", "", shp), ",")[[1]]) else integer(0)
  n <- if (length(dims)) prod(dims) else 1L
  if (descr == "<i8") {
    tmp <- readBin(con, "integer", n = 2L * n, size = 4L, endian = "little", signed = TRUE)
    vals <- tmp[seq.int(1L, length(tmp), by = 2L)]
  } else if (descr == "<u1") {
    vals <- readBin(con, "integer", n = n, size = 1L, endian = "little", signed = FALSE)
  } else if (grepl("^<i", descr)) {
    sz <- as.integer(sub("^<i", "", descr))
    vals <- readBin(con, "integer", n = n, size = sz, endian = "little", signed = TRUE)
  } else {
    size <- switch(descr, "<f8" = 8L, "<f4" = 4L, stop("unsupported descr ", descr))
    vals <- readBin(con, "double", n = n, size = size, endian = "little", signed = TRUE)
  }
  if (length(dims) == 2L) matrix(vals, nrow = dims[1], ncol = dims[2], byrow = TRUE)
  else if (length(dims) == 1L) array(vals, dim = dims)
  else vals
}

.npz_read <- function(path, keys) {
  out <- vector("list", length(keys))
  names(out) <- keys
  for (k in keys) {
    con <- unz(path, paste0(k, ".npy"), open = "rb")
    out[[k]] <- .npy_read(con)
    close(con)
  }
  out
}

# drop each H3 checklist into its 90m cell
h3_data <- function(mask_water = TRUE) {
  c <- fread(file.path(PROC, "fire_h3h4", "checklists.csv"))
  c <- c[richness >= 1]
  c[sev == "", sev := NA_character_]
  if (mask_water) {
    c <- merge(c, fread(file.path(PROC, "fire_h3h4", "checklist_prenbr.csv")),
               by = c("fire_id", "event"), all.x = TRUE, sort = FALSE)
    c <- c[abs(pre) >= 0.05]
  }
  c <- c[order(fire_id, event)]
  rownames(c) <- NULL

  ids <- character(nrow(c))
  for (fid in unique(c$fire_id)) {
    z <- .npz_read(file.path(PROC, "fire_h3h4", "rdnbr", paste0(fid, ".npz")), c("tf", "epsg"))
    tf <- z$tf
    k <- c[fire_id == fid]
    s <- sf::st_transform(
      sf::st_as_sf(k[, .(lon, lat)], coords = c("lon", "lat"), crs = 4326),
      crs = as.integer(z$epsg))
    xy <- sf::st_coordinates(s)
    row <- as.integer(floor((xy[, 2] - tf[6]) / tf[5]))
    col <- as.integer(floor((xy[, 1] - tf[3]) / tf[1]))
    ids[c$fire_id == fid] <- paste0(fid, "_", row, "_", col)
  }

  units <- match(ids, unique(ids))
  cls <- c(low = 0, moderate = 1, high = 2)[c$sev]
  cls <- as.numeric(cls)
  per <- data.table(u = units, k = cls)[, .(mn = min(k, na.rm = TRUE), mx = max(k, na.rm = TRUE),
                                            first = first(k)), by = u]
  per[!is.finite(mn), `:=`(mn = NA_real_, mx = NA_real_)]
  mixed <- sum(per$mn != per$mx, na.rm = TRUE)  # ignore NaN cells
  if (mixed) stop(sprintf("%d cells hold checklists of different classes", mixed))
  ucls <- per[order(u), first]
  list(c = c, units = units, ucls = ucls)
}

# SIMEX bits. matrix power P^lam, NULL when a fractional power goes negative
mpow <- function(P, lam) {
  if (abs(lam - round(lam)) < 1e-12) {
    k <- as.integer(round(lam))
    M <- diag(1, nrow(P))
    for (i in seq_len(k)) M <- M %*% P
    return(M)
  }
  e <- eigen(P)
  w <- e$values
  if (max(abs(Im(w))) > 1e-12 || any(Re(w) <= 0)) return(NULL)
  M <- Re(e$vectors %*% diag(Re(w)^lam, nrow = length(w)) %*% solve(e$vectors))
  if (any(M < -1e-9)) return(NULL)
  M <- pmax(M, 0)
  sweep(M, 2, colSums(M), "/")
}

grid <- function(P) {
  ok <- vapply(FRACTIONAL, function(l) !is.null(mpow(P, l)), logical(1))
  if (all(ok)) FRACTIONAL else INTEGER
}

draw <- function(ucls, P) {
  new <- ucls
  ok <- !is.na(ucls)
  cur <- ucls[ok] + 1L
  u <- runif(sum(ok))
  c1 <- P[1, cur]
  c2 <- c1 + P[2, cur]
  new[ok] <- (u > c1) + (u > c2)
  new
}

relabel <- function(c, ucls, units) {
  cls <- ucls[units]
  sev <- rep(NA_character_, length(cls))
  ok <- !is.na(cls)
  sev[ok] <- LABELS[cls[ok] + 1L]
  d <- copy(c)
  d[["sev"]] <- sev
  d
}

# plain GLM point estimates, SIMEX only uses the mean over the B draws
fit_point <- function(d, outcome) {
  d <- d[!is.na(sev)]
  d <- h3_terms(d)
  d[, nuniq := uniqueN(get(outcome)), by = fp]
  d <- d[nuniq > 1]
  f <- as.formula(paste0(
    outcome, " ~ 0 + factor(fp) + moderate + high + moderate_after + high_after + log_rich"))
  m <- glm(f, data = d, family = binomial,
           control = glm.control(maxit = 100, epsilon = 1e-10))
  coef(m)
}

estimates <- function(d, outcome) {
  b <- fit_point(d, outcome)
  c(high_after = unname(b[["high_after"]]), moderate_after = unname(b[["moderate_after"]]))
}

simex <- function(c, units, ucls, P, outcomes = OUTCOMES, B = 50, fixed_lams = NULL) {
  lams <- if (is.null(fixed_lams)) grid(P) else fixed_lams
  base <- relabel(c, ucls, units)
  th <- setNames(lapply(outcomes, function(o) list("0.0" = estimates(base, o))), outcomes)
  se <- setNames(lapply(outcomes, function(o) list()), outcomes)
  for (lam in lams) {
    Pl <- mpow(P, lam)
    acc <- setNames(lapply(outcomes, function(o) matrix(NA_real_, B, 2L)), outcomes)
    for (b in seq_len(B)) {
      d <- relabel(c, draw(ucls, Pl), units)
      for (o in outcomes) acc[[o]][b, ] <- estimates(d, o)
    }
    for (o in outcomes) {
      th[[o]][[sprintf("%.1f", lam)]] <- colMeans(acc[[o]])
      se[[o]][[sprintf("%.1f", lam)]] <- apply(acc[[o]], 2, sd) / sqrt(B)
    }
  }
  list(th = th, lams = lams, se = se)
}

extrapolate <- function(th, kind = "quadratic") {
  lams <- as.numeric(names(th))
  o <- order(lams)
  lams <- lams[o]
  Y <- do.call(rbind, th[o])
  apply(Y, 2, function(y) {
    if (kind == "quadratic") {
      b <- coef(lm(y ~ lams + I(lams^2)))
      unname(b[1] - b[2] + b[3])
    } else if (kind == "linear") {
      b <- coef(lm(y ~ lams))
      unname(b[1] - b[2])
    } else if (all(y > 0) || all(y < 0)) {
      b <- coef(lm(log(abs(y)) ~ lams))
      unname(sign(y[1]) * exp(b[1] - b[2]))
    } else {
      NA_real_
    }
  })
}

simex_point <- function(variant = "primary", B = 50) {
  h <- h3_data(mask_water = (variant != "unmasked"))
  d <- plot_frames()
  which <- if (variant == "firesev") "firesev" else "picotte"
  P <- error_matrix(d[product == "h3" & plots == which])
  set.seed(7002)
  fit <- simex(h$c, h$units, h$ucls, P, OUTCOMES, B = B)
  th <- fit$th
  res <- list(variant = variant, lams = fit$lams, checklists = nrow(h$c), cells = length(h$ucls))
  for (o in OUTCOMES) {
    res[[o]] <- c(list(means = th[[o]], mc_se = fit$se[[o]]),
                  lapply(c("quadratic", "linear", "loglinear"),
                         function(k) as.numeric(extrapolate(th[[o]], k))))
    names(res[[o]]) <- c("means", "mc_se", "quadratic", "linear", "loglinear")
    cat(sprintf("%s %s: uncorrected high x after %+.3f; SIMEX quadratic %+.3f, linear %+.3f, log-linear %+.3f\n",
                variant, o, th[[o]][["0.0"]][1], res[[o]]$quadratic[1],
                res[[o]]$linear[1], res[[o]]$loglinear[1]))
    cat(sprintf("   Monte Carlo SE of high x after by lambda: %s\n",
                paste(sprintf("%.3f", vapply(fit$se[[o]], `[[`, numeric(1), 1)), collapse = " ")))
  }
  out <- dir_out("fire_maperr")
  write_json(res, file.path(out, paste0("simex_", variant, ".json")),
             pretty = TRUE, auto_unbox = TRUE, digits = NA, na = "null")
  invisible(res)
}

selftest <- function(B = 20) {
  h <- h3_data(mask_water = TRUE)
  c <- h$c; units <- h$units; ucls <- h$ucls
  P <- error_matrix(picotte_matrix())
  cat("Picotte error matrix P(map | field):\n")
  print(round(P, 3))
  cat("lambda grid:", grid(P), "\n")

  set.seed(7004)
  fp <- paste(c$fire_id, c$period, sep = "_")
  naive <- corrected <- numeric(3)
  for (k in 1:3) {
    level <- setNames(rnorm(uniqueN(fp), -1.5, 0.7), unique(fp))
    t <- ucls[units]
    hi <- as.numeric(!is.na(t) & t == 2)
    mo <- as.numeric(!is.na(t) & t == 1)
    after <- as.numeric(c$period == "after")
    eta <- level[fp] + 0.3 * hi + 0.1 * mo + 1.0 * hi * after + 0.4 * mo * after +
      0.5 * log(as.numeric(c$richness))
    d <- copy(c)
    d[["synth"]] <- as.integer(runif(nrow(c)) < 1 / (1 + exp(-eta)))
    th <- simex(d, units, draw(ucls, P), P, "synth", B = B)$th
    naive[k] <- th[["synth"]][["0.0"]][1]
    corrected[k] <- extrapolate(th[["synth"]])[1]
    cat(sprintf("   data set %d: planted +1.000, uncorrected %+.3f, SIMEX %+.3f\n",
                k, naive[k], corrected[k]))
  }
  n <- mean(naive); s <- mean(corrected)
  ok <- abs(s - 1.0) < abs(n - 1.0) / 2
  cat(sprintf("self-test: mean uncorrected %+.3f, mean SIMEX %+.3f; bias %+.3f -> %+.3f -> %s\n",
              n, s, n - 1, s - 1, if (ok) "PASS" else "FAIL"))
  out <- dir_out("fire_maperr")
  write_json(list(naive = naive, simex = corrected, pass = ok),
             file.path(out, "selftest.json"), pretty = TRUE, auto_unbox = TRUE, digits = NA, na = "null")
  invisible(ok)
}

# one joint bootstrap draw: 1-deg cells and validation fires together
rep_once <- function(s, h, f, B = 5) {
  set.seed(7003L + s)
  c <- h$c; units <- h$units; ucls <- h$ucls
  by_cell <- split(seq_len(nrow(c)), c$cell)
  cells <- sort(names(by_cell))
  idx <- by_cell[cells[sample(length(cells), length(cells), replace = TRUE)]]
  rows <- unlist(idx, use.names = FALSE)
  copyid <- rep(seq_along(idx), lengths(idx))
  d <- c[rows]
  d[["cell"]] <- paste0(d$cell, "_", copyid)
  d[["fire_id"]] <- paste0(d$fire_id, "_", copyid)
  key <- paste0(units[rows], "_", copyid)
  u2 <- match(key, unique(key))
  uc2 <- numeric(max(u2))
  uc2[u2] <- ucls[units[rows]]

  by_fire <- split(seq_len(nrow(f)), f$fire)
  fires <- sort(names(by_fire))
  repeat {
    cm <- confusion(f[unlist(by_fire[fires[sample(length(fires), length(fires), replace = TRUE)]],
                             use.names = FALSE)])
    if (all(colSums(cm) > 0)) break
  }
  P <- sweep(cm, 2, colSums(cm), "/")
  fixed_lams <- grid(error_matrix(f))
  th <- simex(d, u2, uc2, P, OUTCOMES, B = B, fixed_lams = fixed_lams)$th
  list(rep = s, lams = fixed_lams,
       open_naive = as.numeric(th$open[["0.0"]]),
       open_simex = as.numeric(extrapolate(th$open)),
       canopy_naive = as.numeric(th$canopy[["0.0"]]),
       canopy_simex = as.numeric(extrapolate(th$canopy)))
}

boot <- function(reps = 100, B = 5, workers = max(1L, parallel::detectCores() - 4L)) {
  out <- dir_out("fire_maperr")
  path <- file.path(out, "boot.jsonl")
  done <- integer(0)
  if (file.exists(path)) {
    lines <- readLines(path, warn = FALSE)
    lines <- lines[nzchar(lines)]
    done <- vapply(lines, function(l) as.integer(fromJSON(l, simplifyVector = FALSE)$rep), integer(1))
  }
  todo <- setdiff(0:(reps - 1L), done)
  cat(sprintf("bootstrap draws done %d, to do %d\n", length(done), length(todo)), flush = TRUE)
  if (!length(todo)) return(invisible(NULL))
  h <- h3_data(mask_water = TRUE)
  f <- picotte_matrix()

  run <- function(s) rep_once(s, h, f, B)
  if (workers > 1L && length(todo) > 1L) {
    cl <- parallel::makeCluster(min(workers, length(todo)))
    on.exit(parallel::stopCluster(cl), add = TRUE)
    parallel::clusterEvalQ(cl, suppressPackageStartupMessages(library(data.table)))
    parallel::clusterExport(cl, c("h", "f", "B", "rep_once", "simex", "relabel", "draw",
                                  "estimates", "fit_point", "h3_terms", "mpow", "grid",
                                  "extrapolate", "confusion", "LABELS", "OUTCOMES",
                                  "FRACTIONAL", "INTEGER"), envir = environment())
    res <- parallel::parLapply(cl, todo, run)
  } else {
    res <- lapply(todo, run)
  }
  for (r in res) {
    cat(jsonlite::toJSON(r, auto_unbox = TRUE, digits = NA), "\n", sep = "", file = path, append = TRUE)
    cat("draw", r$rep, "done\n", flush = TRUE)
  }
  invisible(res)
}

# area shares after the error adjustment
area <- function() {
  P <- error_matrix(picotte_matrix())
  fc <- sf::st_read(file.path(PROC, "fire_h3h4", "fires.geojson"), quiet = TRUE)
  rows <- list(); skipped <- character(0)
  for (i in seq_len(nrow(fc))) {
    p <- fc[i, ]
    fid <- p$fire_id
    z <- .npz_read(file.path(PROC, "fire_h3h4", "rdnbr", paste0(fid, ".npz")), c("rdnbr", "tf", "epsg"))
    nb <- .npz_read(file.path(PROC, "fire_r1", "nbr", paste0(fid, ".npz")), c("pre_none", "tf"))
    a <- z$rdnbr; pre <- nb$pre_none
    if (!identical(dim(a), dim(pre)) || !isTRUE(all.equal(as.numeric(z$tf), as.numeric(nb$tf), tolerance = 1e-9))) {
      skipped <- c(skipped, fid)
      next
    }
    tf <- z$tf
    r <- terra::rast(nrows = nrow(a), ncols = ncol(a),
                     xmin = tf[3], xmax = tf[3] + tf[1] * ncol(a),
                     ymin = tf[6] + tf[5] * nrow(a), ymax = tf[6],
                     crs = paste0("EPSG:", as.integer(z$epsg)))
    terra::values(r) <- as.vector(t(a))
    poly <- sf::st_transform(sf::st_geometry(p), as.integer(z$epsg))
    inside <- terra::values(terra::rasterize(terra::vect(poly), r, background = 0)) == 1
    ok <- inside & is.finite(as.vector(t(a))) & abs(as.vector(t(pre))) >= 0.05
    counts <- tabulate(findInterval(as.vector(t(a))[ok], H3_THR) + 1L, nbins = 3L)
    pm <- counts / max(sum(counts), 1)
    adj <- solve(P, pm)
    clipped <- any(adj < 0)
    adj <- pmax(adj, 0); adj <- adj / sum(adj)
    rows[[length(rows) + 1L]] <- data.table(
      fire_id = fid, set = p$src, cells = sum(counts),
      map_low = pm[1], map_moderate = pm[2], map_high = pm[3],
      adj_low = adj[1], adj_moderate = adj[2], adj_high = adj[3], clipped = clipped)
  }
  r <- rbindlist(rows)
  out <- dir_out("fire_maperr")
  fwrite(r, file.path(out, "area.csv"))
  w <- r$cells / sum(r$cells)
  pm_pooled <- vapply(LABELS, function(l) sum(w * r[[paste0("map_", l)]]), numeric(1))
  adj_pooled <- solve(P, pm_pooled)
  cat(sprintf("fires %d (skipped, grids differ: %d); per-fire clipped at 0: %d; pooled clipped: %s\n",
              nrow(r), length(skipped), sum(r$clipped), any(adj_pooled < 0)))
  for (i in seq_along(LABELS)) {
    l <- LABELS[i]
    cat(sprintf("   area-weighted %s share: map %.3f, pooled adjusted %.3f (per-fire clipped avg %.3f)\n",
                l, pm_pooled[i], adj_pooled[i], sum(w * r[[paste0("adj_", l)]])))
  }
  for (s in sort(unique(r$set))) {
    g <- r[set == s]
    cat(sprintf("   %s fires (%d): median high share, map %.3f, adjusted %.3f\n",
                s, nrow(g), median(g$map_high), median(g$adj_high)))
  }
  for (col in c("map_high", "adj_high")) {
    a_ <- r[set == "pilot"][[col]]; b_ <- r[set == "confirm"][[col]]
    cat(sprintf("   %s: Mann-Whitney exploration vs confirmation p = %.4f\n",
                col, wilcox.test(a_, b_)$p.value))
  }
  invisible(r)
}

report <- function() {
  out <- dir_out("fire_maperr")
  lines <- readLines(file.path(out, "boot.jsonl"), warn = FALSE)
  b <- rbindlist(lapply(lines[nzchar(lines)], function(l) {
    x <- fromJSON(l, simplifyVector = FALSE)
    data.table(rep = x$rep, lams = paste(unlist(x$lams), collapse = ","),
               open_naive = x$open_naive[[1]], open_simex = x$open_simex[[1]],
               canopy_naive = x$canopy_naive[[1]], canopy_simex = x$canopy_simex[[1]])
  }))
  sp <- fromJSON(file.path(out, "simex_primary.json"), simplifyVector = FALSE)
  cat(sprintf("bootstrap draws: %d; lambda grids used: %s\n", nrow(b),
              paste(names(table(b$lams)), table(b$lams), sep = ":", collapse = ", ")))
  for (o in c("open", "canopy")) {
    sign <- if (o == "open") 1 else -1
    naive <- sp[[o]]$means[["0.0"]][[1]]
    corr <- sp[[o]]$quadratic[[1]]
    nb <- b[[paste0(o, "_naive")]]; cb <- b[[paste0(o, "_simex")]]
    nq <- quantile(nb, c(0.025, 0.975), type = 7); cq <- quantile(cb, c(0.025, 0.975), type = 7)
    holds <- if (sign > 0) cq[1] > 0 else cq[2] < 0
    cat(sprintf("%s: high x after uncorrected %+.3f (bootstrap 95%% %+.3f to %+.3f); corrected %+.3f (95%% %+.3f to %+.3f), odds x%.2f; attenuation factor %.2f -> H3 %s after correction\n",
                o, naive, nq[1], nq[2], corr, cq[1], cq[2], exp(corr), naive / corr,
                if (holds) "holds" else "does NOT hold"))
    m0 <- sp[[o]]$means[["0.0"]][[2]]; m1 <- sp[[o]]$quadratic[[2]]
    cat(sprintf("   moderate x after: uncorrected %+.3f, corrected %+.3f\n", m0, m1))
  }
}

if (sys.nframe() == 0L) {
  args <- commandArgs(TRUE)
  if (!length(args)) stop("usage: map_error.R accuracy|selftest|simex|boot|area|report")
  int_arg <- function(i, default) if (length(args) >= i && nzchar(args[i])) as.integer(args[i]) else default
  switch(args[1],
         accuracy = accuracy(),
         selftest = selftest(int_arg(2, 20L)),
         simex = simex_point(if (length(args) >= 2) args[2] else "primary", int_arg(3, 50L)),
         boot = boot(int_arg(2, 100L), int_arg(3, 5L), int_arg(4, max(1L, parallel::detectCores() - 4L))),
         area = area(),
         report = report(),
         stop("unknown command: ", args[1]))
}
