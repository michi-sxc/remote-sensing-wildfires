# eBird models E1-E4, run off the checklists_ebd.csv extract.
# `run`, `selftest`, or one test at a time (E1-E4, controls).
# was 12+ separate r files. merged into this with DeepSeek, so some of it is still weird.

here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])))
source(file.path(here, "common.R"))

suppressPackageStartupMessages({
  library(data.table)
  library(jsonlite)
})

GROUPS <- list(
  open   = c("Sialia currucoides", "Sialia mexicana", "Troglodytes aedon",
             "Passerina amoena", "Contopus cooperi"),
  canopy = c("Regulus satrapa", "Certhia americana", "Sitta canadensis",
             "Setophaga townsendi", "Empidonax hammondii"),
  water  = c("Anas platyrhynchos", "Branta canadensis", "Mergus merganser",
             "Actitis macularius", "Megaceryle alcyon"),
  bbwo   = c("Picoides arcticus")
)

MODERATE <- 0.166
HIGH <- 0.762
NBR_WATER <- 0.05
EFFORT <- c("log_dur", "log_dist", "travelling", "log_obs", "h_8_11", "h_11", "doy_z", "doy_z2")

ZONE_DIR <- file.path(PROC, "fire_ebd_zones")
NBR_DIR <- file.path(PROC, "fire_r1", "nbr")

.LOG_FILE <- NULL
say <- function(...) {
  txt <- paste0(...)
  cat(txt, "\n", sep = "")
  if (!is.null(.LOG_FILE)) cat(txt, "\n", sep = "", file = .LOG_FILE, append = TRUE)
}

# tiny npy/npz reader, because R has nothing that reads python's rasters

read_npy <- function(path) {
  con <- file(path, "rb")
  on.exit(close(con))
  readBin(con, "raw", 6)                     
  ver <- readBin(con, "integer", size = 1, n = 2, signed = FALSE)
  hlen <- if (ver[1] == 1L) {
    readBin(con, "integer", size = 2, n = 1, endian = "little", signed = FALSE)
  } else {
    readBin(con, "integer", size = 4, n = 1, endian = "little", signed = FALSE)
  }
  hdr <- rawToChar(readBin(con, "raw", hlen))
  descr <- sub(".*'descr': *'([^']+)'.*", "\\1", hdr)
  stxt <- sub(".*'shape': *\\(([^)]*)\\).*", "\\1", hdr)
  shape <- as.integer(strsplit(gsub("[[:space:]]", "", stxt), ",", fixed = TRUE)[[1]])
  shape <- shape[!is.na(shape)]
  fortran <- grepl("'fortran_order': *True", hdr)
  kind <- sub("^[<>=|]([a-zA-Z]).*$", "\\1", descr)
  size <- as.integer(sub("^[<>=|][a-zA-Z]([0-9]+)$", "\\1", descr))
  if (identical(kind, "U")) return(NULL)       # string arrays, not needed here
  n <- if (length(shape)) prod(shape) else 1L
  vals <- if (kind == "b") {
    as.logical(readBin(con, "integer", n = n, size = 1, signed = FALSE))
  } else if (kind %in% c("i", "u") && size == 8L) {
    # low 32 bits of int64, EPSG codes fit fine
    tmp <- readBin(con, "integer", n = 2L * n, size = 4, endian = "little", signed = kind == "i")
    tmp[seq.int(1L, length(tmp), by = 2L)]
  } else if (kind %in% c("i", "u")) {
    readBin(con, "integer", n = n, size = size, endian = "little", signed = kind == "i")
  } else {
    readBin(con, "numeric", n = n, size = size, endian = "little")
  }
  if (length(shape) == 0) return(vals[1])
  if (length(shape) == 1) return(vals)
  if (fortran) matrix(vals, nrow = shape[1], ncol = shape[2])
  else matrix(vals, nrow = shape[1], ncol = shape[2], byrow = TRUE)
}

read_npz <- function(path) {
  ex <- tempfile("npz")
  dir.create(ex)
  on.exit(unlink(ex, recursive = TRUE), add = TRUE)
  fs <- unzip(path, exdir = ex)
  out <- list()
  for (f in fs) {
    if (grepl("\\.npy$", f)) {
      v <- read_npy(f)
      if (!is.null(v)) out[[sub("\\.npy$", "", basename(f))]] <- v
    }
  }
  out
}

raster_value <- function(a, gt, lon, lat) {
  col <- floor((lon - gt[3]) / gt[1])
  row <- floor((lat - gt[6]) / gt[5])
  ok <- !is.na(row) & !is.na(col) & row >= 0 & row < nrow(a) & col >= 0 & col < ncol(a)
  v <- rep(NA_real_, length(lon))
  v[ok] <- a[cbind(as.integer(row[ok]) + 1L, as.integer(col[ok]) + 1L)]
  v
}

load_fires <- function() {
  fc <- fromJSON(file.path(PROC, "fire_h3h4", "fires.geojson"), simplifyVector = FALSE)
  setNames(lapply(fc$features, `[[`, "properties"),
           vapply(fc$features, function(f) f$properties$fire_id, character(1)))
}

fire_geometries <- function() {
  fc <- fromJSON(file.path(PROC, "fire_h3h4", "fires.geojson"), simplifyVector = FALSE)
  setNames(lapply(fc$features, `[[`, "geometry"),
           vapply(fc$features, function(f) f$properties$fire_id, character(1)))
}

fires_table <- function(fires) {
  rbindlist(lapply(names(fires), function(fid) {
    p <- fires[[fid]]
    data.table(fire_id = fid, year = as.integer(p$year),
               lat = as.numeric(p$latitude), lon = as.numeric(p$longitude),
               dnbr_offst = as.numeric(p$dnbr_offst %||% 0))
  }))
}

# checklist filtering + effort covariates
checklist_table <- function(max_distance_km, fires) {
  f <- fires_table(fires)
  x <- fread(file.path(PROC, "fire_ebd", "checklists_ebd.csv"),
             na.strings = c("", "NA"), showProgress = FALSE)
  setnames(x, c("SAMPLING EVENT IDENTIFIER", "OBSERVER ID", "PROTOCOL TYPE", "DURATION MINUTES",
                "EFFORT DISTANCE KM", "NUMBER OBSERVERS", "ALL SPECIES REPORTED",
                "GROUP IDENTIFIER", "TIME OBSERVATIONS STARTED"),
           c("event", "observer", "protocol", "duration", "distance", "observers",
             "complete", "group", "start"))
  x[is.na(species), species := ""]
  n_before <- nrow(x)

  # stationary counts -> 0 km
  x[, distance := suppressWarnings(as.numeric(distance))]
  x[is.na(distance), distance := 0]
  x[, duration := suppressWarnings(as.numeric(duration))]
  x[, observers := suppressWarnings(as.numeric(observers))]
  x[, complete := suppressWarnings(as.numeric(complete))]
  x[, protocol := tolower(trimws(as.character(protocol)))]
  no_effort <- is.na(x$duration) | is.na(x$observers)
  passes <- !is.na(x$complete) & x$complete == 1 &
    !is.na(x$protocol) & x$protocol %chin% c("stationary", "traveling", "travelling") &
    !is.na(x$duration) & x$duration >= 5 & x$duration <= 300 &
    !is.na(x$distance) & x$distance <= max_distance_km &
    !is.na(x$observers) & x$observers <= 10
  x <- x[passes & !no_effort]

  # dedup shared checklists, same group is one row
  m <- regexpr("[0-9]+", x$event)
  x[, event_number := NA_real_]
  x[which(m > 0), event_number := as.numeric(regmatches(event, m)[m > 0])]
  shared <- !is.na(x$group) & trimws(x$group) != ""
  idx <- which(shared)
  if (length(idx)) {
    idx <- idx[order(x$event_number[idx], na.last = TRUE)]
    drop <- idx[duplicated(x[idx, .(fire_id, zone, group)])]
    if (length(drop)) x <- x[-drop]
  }
  say(sprintf("   filters (complete, stationary/travelling, 5-300 min, <= %s km, <= 10 observers, one per group): %d -> %d rows; %d dropped for missing effort",
              format(max_distance_km, trim = TRUE), n_before, nrow(x), sum(no_effort)))

  sp <- strsplit(x$species, "|", fixed = TRUE)
  x[, richness := vapply(sp, function(s) sum(nzchar(s)), integer(1))]
  for (g in names(GROUPS)) {
    nm <- GROUPS[[g]]
    x[, (g) := vapply(sp, function(s) as.integer(any(s %in% nm)), integer(1))]
  }
  x <- x[richness >= 1]

  date <- as.Date(x[["OBSERVATION DATE"]], format = "%Y-%m-%d")
  x[, year := as.integer(format(date, "%Y"))]
  doy <- as.integer(format(date, "%j"))
  x[, doy_z := (doy - 166) / 26]
  x[, doy_z2 := doy_z^2]
  hour <- suppressWarnings(as.numeric(substr(x$start, 1, 2)))
  hour[is.na(hour)] <- 8
  x[, h_8_11 := as.numeric(hour >= 8 & hour < 11)]
  x[, h_11 := as.numeric(hour >= 11)]
  x[, log_dur := log(duration)]
  x[, log_dist := log1p(distance)]
  x[, log_obs := log(pmax(observers, 1))]
  x[, travelling := as.numeric(protocol != "stationary")]
  x[, log_rich := log(richness)]
  x[, after := as.numeric(period == "after")]
  x[, inside := as.numeric(zone == "inside")]
  x[, cell := paste(floor(f$lat[match(fire_id, f$fire_id)]),
                    floor(f$lon[match(fire_id, f$fire_id)]), sep = "_")]
  x[]
}

# matched forest ring mask
in_matched_ring <- function(df) {
  matched <- rep(FALSE, nrow(df))
  ii <- which(df$zone == "ring")
  fids <- unique(df$fire_id[ii])
  for (fid in fids) {
    p <- file.path(ZONE_DIR, paste0(fid, ".npz"))
    if (!file.exists(p)) next
    z <- read_npz(p)
    j <- ii[df$fire_id[ii] == fid]
    lc <- raster_value(z$lc, z$lc_tf, df$LONGITUDE[j], df$LATITUDE[j])
    el <- raster_value(z$dem, z$dem_tf, df$LONGITUDE[j], df$LATITUDE[j])
    matched[j] <- !is.na(lc) & !is.na(el) & lc >= 50 & lc <= 90 &
      el >= z$p10 & el <= z$p90
  }
  matched
}

to_utm <- function(lon, lat, epsg) {
  ok <- !is.na(lon) & !is.na(lat)
  x <- rep(NA_real_, length(lon))
  y <- x
  if (any(ok)) {
    p <- sf::st_as_sf(data.frame(lon = lon[ok], lat = lat[ok]),
                      coords = c("lon", "lat"), crs = 4326)
    p <- sf::st_transform(p, epsg)
    xy <- sf::st_coordinates(p)
    x[ok] <- xy[, 1]
    y[ok] <- xy[, 2]
  }
  list(x = x, y = y)
}

# boxcar sum, matches scipy's uniform_filter
box_sum <- function(m, w) {
  if (w <= 1) return(m)
  h <- (w - 1L) %/% 2L
  nr <- nrow(m); nc <- ncol(m)
  p <- matrix(0, nr + 2L * h, nc + 2L * h)
  p[(h + 1L):(h + nr), (h + 1L):(h + nc)] <- m
  s <- matrix(0, nr, nc)
  for (di in 0:(w - 1L)) {
    for (dj in 0:(w - 1L)) {
      s <- s + p[(1L + di):(nr + di), (1L + dj):(nc + dj)]
    }
  }
  s
}

# stick 270m RdNBR severity onto the rows
add_severity <- function(df, fires, window = 3, era_thresholds = FALSE) {
  d <- copy(df)
  limits <- NULL
  if (era_thresholds) {
    r <- fread(file.path(PROC, "fire_r1", "r1_partc.csv"))
    row <- r[scale == "30 m" & composite == "median" & index == "RdNBR" & offset == "mtbs"][1]
    limits <- c(row$thr_moderate_new, row$thr_high_new)
  }
  value <- rep(NA_real_, nrow(d))
  sev <- rep(NA_character_, nrow(d))
  d[, block := NA_character_]

  for (fid in unique(d$fire_id)) {
    z <- read_npz(file.path(NBR_DIR, paste0(fid, ".npz")))
    pre <- z$pre_none
    post <- z$post_none
    offset <- (fires[[fid]]$dnbr_offst %||% 0) / 1000
    rdnbr <- (pre - post - offset) / sqrt(pmax(abs(pre), 0.001))
    rdnbr[abs(pre) < NBR_WATER] <- NA_real_
    if (window > 1) {
      valid <- is.finite(rdnbr)
      total <- box_sum(ifelse(valid, rdnbr, 0), window) / (window * window)
      share <- box_sum(valid * 1, window) / (window * window)
      rdnbr <- ifelse(share >= 0.5, total / share, NA_real_)
    }

    j <- which(d$fire_id == fid)
    xy <- to_utm(d$LONGITUDE[j], d$LATITUDE[j], z$epsg)
    gt <- z$tf
    col <- floor((xy$x - gt[3]) / gt[1])
    row <- floor((xy$y - gt[6]) / gt[5])
    v <- rep(NA_real_, length(j))
    on <- !is.na(row) & !is.na(col) & row >= 0 & row < nrow(rdnbr) & col >= 0 & col < ncol(rdnbr)
    v[on] <- rdnbr[cbind(as.integer(row[on]) + 1L, as.integer(col[on]) + 1L)]

    value[j] <- v
    mod <- MODERATE; hi <- HIGH
    if (!is.null(limits) && as.integer(fires[[fid]]$year) >= 2014) {
      mod <- limits[1]; hi <- limits[2]
    }
    lab <- ifelse(v >= hi, "high", ifelse(v >= mod, "moderate", "low"))
    lab[is.na(v)] <- NA_character_
    sev[j] <- lab
    d$block[j] <- paste0(fid, "_", row %/% 3, "_", col %/% 3)
  }
  d[, `:=`(s1 = value, sev = sev)]
  d[]
}

# the models themselves
dummies <- function(f) {
  f <- factor(f)
  if (nlevels(f) == 1L) {
    m <- matrix(1, nrow = length(f), ncol = 1)
    colnames(m) <- levels(f)
    return(m)
  }
  m <- model.matrix(~ 0 + f)
  colnames(m) <- levels(f)
  m
}

drop_constant_fire_periods <- function(df, outcome) {
  d <- copy(df)
  d[, fp := paste(fire_id, period, sep = "_")]
  d[, keep_fp := uniqueN(get(outcome)) > 1, by = fp]
  d[keep_fp == TRUE]
}

# cluster-robust vcov, matching statsmodels
cluster_vcov_X <- function(X, y, mu, cluster, df_correction = TRUE) {
  w <- mu * (1 - mu)
  bread <- tryCatch(solve(crossprod(X, X * w)), error = function(e) NULL)
  if (is.null(bread)) return(NULL)
  scores <- X * (y - mu)
  agg <- rowsum(scores, cluster)
  G <- nrow(agg); N <- nrow(X); K <- ncol(X)
  V <- bread %*% crossprod(agg) %*% bread
  if (df_correction) V <- V * (G / (G - 1)) * ((N - 1) / (N - K))
  V
}

cluster_vcov_ols <- function(X, resid, cluster, df_correction = TRUE) {
  bread <- tryCatch(solve(crossprod(X)), error = function(e) NULL)
  if (is.null(bread)) return(NULL)
  scores <- X * resid
  agg <- rowsum(scores, cluster)
  G <- nrow(agg); N <- nrow(X); K <- ncol(X)
  V <- bread %*% crossprod(agg) %*% bread
  if (df_correction) V <- V * (G / (G - 1)) * ((N - 1) / (N - K))
  V
}

fit_logit <- function(d, outcome, fixed_effects, terms) {
  FE <- do.call(cbind, fixed_effects)
  storage.mode(FE) <- "double"
  sf <- apply(FE, 2, sd)
  FE <- FE[, !is.na(sf) & sf > 0, drop = FALSE]
  if (ncol(FE) > 1L && length(fixed_effects) > 1L) {
    q <- qr(FE, tol = 1e-10)
    if (q$rank < ncol(FE)) {
      FE <- FE[, sort(q$pivot[seq_len(q$rank)]), drop = FALSE]
    }
  }
  X <- cbind(FE, as.matrix(d[, ..terms]))
  storage.mode(X) <- "double"
  s <- apply(X, 2, sd)
  X <- X[, !is.na(s) & s > 0, drop = FALSE]
  y <- as.numeric(d[[outcome]])
  fit <- tryCatch(
    suppressWarnings(glm.fit(X, y, family = binomial(),
                             control = glm.control(maxit = 100, epsilon = 1e-10))),
    error = function(e) NULL)
  if (is.null(fit)) {
    return(list(coef = setNames(rep(NA_real_, ncol(X)), colnames(X)),
                se = setNames(rep(NA_real_, ncol(X)), colnames(X)),
                n = nrow(d), fires = uniqueN(d$fire_id), converged = FALSE))
  }
  V <- cluster_vcov_X(X, y, fit$fitted.values, d$cell)
  se <- if (is.null(V)) rep(NA_real_, ncol(X)) else sqrt(pmax(diag(V), 0))
  names(se) <- colnames(X)
  list(coef = fit$coefficients, se = se, n = nrow(d),
       fires = uniqueN(d$fire_id), converged = fit$converged)
}

fit_e1 <- function(df, outcome) {
  d <- drop_constant_fire_periods(df, outcome)
  cells <- d[, .N, by = .(fire_id, zone, period)]
  wide <- dcast(cells, fire_id ~ zone + period, value.var = "N", fill = 0)
  vcols <- setdiff(names(wide), "fire_id")
  usable <- if (length(vcols) == 4) {
    wide$fire_id[apply(as.matrix(wide[, ..vcols]) >= 20, 1, all)]
  } else character(0)
  d <- d[fire_id %chin% usable]
  d[, inside_after := inside * after]

  fe <- list(dummies(d$fp), dummies(d$fire_id) * d$inside)
  colnames(fe[[2]]) <- paste0("in_", colnames(fe[[2]]))
  fit_logit(d, outcome, fe, c("inside_after", EFFORT))
}

fit_e2 <- function(df, outcome, observer_effects = FALSE) {
  d <- drop_constant_fire_periods(df[!is.na(sev)], outcome)
  d[, moderate := as.numeric(sev == "moderate")]
  d[, high := as.numeric(sev == "high")]
  d[, moderate_after := moderate * after]
  d[, high_after := high * after]

  fe <- list(dummies(d$fp))
  if (observer_effects) {
    cnt <- d[, .N, by = observer]
    vr <- d[, .(v = uniqueN(get(outcome)) > 1), by = observer]
    n_chk <- cnt$N[match(d$observer, cnt$observer)]
    varies <- vr$v[match(d$observer, vr$observer)]
    qual <- !is.na(n_chk) & n_chk >= 2 & !is.na(varies) & varies
    obs2 <- ifelse(qual, as.character(d$observer), "other")
    D <- dummies(obs2)
    if ("other" %in% colnames(D)) {
      D <- D[, setdiff(colnames(D), "other"), drop = FALSE]
    } else {
      D <- D[, -1, drop = FALSE]
    }
    colnames(D) <- paste0("obs_", colnames(D))
    fe <- c(fe, list(D))
  }
  fit_logit(d, outcome, fe,
            c("moderate", "high", "moderate_after", "high_after", "log_rich", EFFORT))
}

estimable <- function(e) {
  all(is.finite(c(e$coef, e$lo, e$hi))) && abs(e$coef) < 10
}

estimate <- function(fit, term) {
  b <- unname(fit$coef[term])
  s <- unname(fit$se[term])
  if (!length(b)) b <- NA_real_
  if (!length(s)) s <- NA_real_
  list(term = term, coef = b, se = s, lo = b - 1.96 * s, hi = b + 1.96 * s,
       p = 2 * pnorm(-abs(b / s)), n = fit$n, fires = fit$fires)
}

report <- function(label, fit, term) {
  e <- estimate(fit, term)
  note <- if (!estimable(e)) "  <- not estimable (separation or no finite interval)" else ""
  ci <- sprintf("%+.3f [%+.3f, %+.3f]", e$coef, e$lo, e$hi)
  say(sprintf("   %s: %s %s, OR %s, p = %s (%d checklists, %d fires)%s",
              label, term, ci,
              if (is.finite(exp(e$coef))) sprintf("%.2f", exp(e$coef)) else "inf",
              if (is.finite(e$p)) sprintf("%.2g", e$p) else "nan",
              e$n, e$fires, note))
  invisible(e)
}

fire_contrasts <- function(df, grp) {
  rows <- list()
  for (fid in unique(df$fire_id)) {
    sub <- df[fire_id == fid]
    counts <- sub[, .(hits = sum(get(grp)), n = .N), by = .(zone, period)]
    if (nrow(counts) < 4 || any(counts$n < 20) || sum(counts$hits) == 0) next
    getv <- function(z, p, v) {
      r <- counts[zone == z & period == p]
      if (!nrow(r)) NA_real_ else as.numeric(r[[v]])
    }
    lg <- function(z, p) {
      h <- getv(z, p, "hits"); n <- getv(z, p, "n")
      log((h + 0.5) / (n - h + 0.5))
    }
    inside_change <- lg("inside", "after") - lg("inside", "before")
    ring_change <- lg("ring", "after") - lg("ring", "before")
    rows[[length(rows) + 1L]] <- data.table(fire_id = fid,
                                            delta = inside_change - ring_change,
                                            cell = sub$cell[1])
  }
  if (!length(rows)) return(data.table(fire_id = character(), delta = numeric(), cell = character()))
  rbindlist(rows)
}

control_contrast <- function(df, grp, n_boot = 2000) {
  ct <- fire_contrasts(df, grp)
  if (nrow(ct) < 3) return(c(median = NaN, lo = NaN, hi = NaN, fires = nrow(ct)))
  set.seed(2026)
  uc <- unique(ct$cell)
  members <- split(seq_len(nrow(ct)), ct$cell)
  med <- numeric(n_boot)
  for (b in seq_len(n_boot)) {
    drawn <- sample(uc, length(uc), replace = TRUE)
    idx <- unlist(members[drawn], use.names = FALSE)
    med[b] <- median(ct$delta[idx])
  }
  ci <- quantile(med, c(0.025, 0.975), type = 7, na.rm = TRUE)
  c(median = median(ct$delta), lo = unname(ci[1]), hi = unname(ci[2]), fires = nrow(ct))
}

fire_sfc <- function(geom, epsg) {
  polys <- if (identical(geom$type, "Polygon")) list(geom$coordinates) else geom$coordinates
  sfc <- sf::st_sfc(lapply(polys, function(rings) {
    sf::st_polygon(lapply(rings, function(ring) {
      m <- do.call(rbind, lapply(ring, function(p) c(as.numeric(p[[1]]), as.numeric(p[[2]]))))
      if (!isTRUE(all.equal(m[1, ], m[nrow(m), ]))) m <- rbind(m, m[1, ])
      m
    }))
  }), crs = 4326)
  sf::st_transform(sfc, epsg)
}

cell_centres <- function(gt, nr, nc) {
  rr <- rep(seq_len(nr), times = nc)
  cc <- rep(seq_len(nc), each = nr)
  list(x = gt[3] + (cc - 0.5) * gt[1] + (rr - 0.5) * gt[2],
       y = gt[6] + (cc - 0.5) * gt[4] + (rr - 0.5) * gt[5])
}

.SHARE_CACHE <- new.env(parent = emptyenv())

high_severity_share <- function(fire_ids, geoms, fires) {
  out <- rep(NA_real_, length(fire_ids))
  names(out) <- fire_ids
  for (i in seq_along(fire_ids)) {
    fid <- fire_ids[i]
    if (exists(fid, envir = .SHARE_CACHE, inherits = FALSE)) {
      out[i] <- get(fid, envir = .SHARE_CACHE)
      next
    }
    z <- read_npz(file.path(NBR_DIR, paste0(fid, ".npz")))
    pre <- z$pre_none; post <- z$post_none
    offset <- (fires[[fid]]$dnbr_offst %||% 0) / 1000
    rdnbr <- (pre - post - offset) / sqrt(pmax(abs(pre), 0.001))
    rdnbr[abs(pre) < NBR_WATER] <- NA_real_
    poly <- fire_sfc(geoms[[fid]], z$epsg)
    cc <- cell_centres(z$tf, nrow(rdnbr), ncol(rdnbr))
    pts <- sf::st_as_sf(data.frame(x = cc$x, y = cc$y), coords = c("x", "y"), crs = z$epsg)
    inside <- matrix(lengths(sf::st_intersects(pts, poly)) > 0L,
                     nrow = nrow(rdnbr), ncol = ncol(rdnbr))
    valid <- inside & is.finite(rdnbr)
    val <- if (any(valid)) mean(rdnbr[valid] >= HIGH) else NA_real_
    assign(fid, val, envir = .SHARE_CACHE)
    out[i] <- val
  }
  out
}

fit_e4 <- function(df, grp, fires, geoms, n_boot = 2000) {
  ct <- fire_contrasts(df, grp)
  if (nrow(ct) < 3) {
    return(list(est = list(term = "rho", coef = NA_real_, lo = NA_real_, hi = NA_real_,
                           p = NA_real_, n = nrow(ct), fires = nrow(ct)),
                contrasts = ct))
  }
  ct[, share := high_severity_share(fire_id, geoms, fires)]
  ct <- ct[!is.na(delta) & !is.na(share)]
  if (nrow(ct) < 3) {
    return(list(est = list(term = "rho", coef = NA_real_, lo = NA_real_, hi = NA_real_,
                           p = NA_real_, n = nrow(ct), fires = nrow(ct)),
                contrasts = ct))
  }
  rho <- suppressWarnings(cor(ct$delta, ct$share, method = "spearman"))
  p <- tryCatch(cor.test(ct$delta, ct$share, method = "spearman")$p.value,
                error = function(e) NA_real_)
  set.seed(20201)
  dr <- numeric(n_boot)
  for (b in seq_len(n_boot)) {
    i <- sample.int(nrow(ct), nrow(ct), replace = TRUE)
    dr[b] <- suppressWarnings(cor(ct$delta[i], ct$share[i], method = "spearman"))
  }
  ci <- quantile(dr, c(0.025, 0.975), type = 7, na.rm = TRUE)
  list(est = list(term = "rho", coef = rho, lo = unname(ci[1]), hi = unname(ci[2]),
                  p = p, n = nrow(ct), fires = nrow(ct)),
       contrasts = ct)
}

effort_shift <- function(df) {
  d <- copy(df)
  d[, fp := paste(fire_id, period, sep = "_")]
  d[, inside_after := inside * after]
  X <- cbind(dummies(d$fp), dummies(d$fire_id) * d$inside,
             inside_after = d$inside_after)
  storage.mode(X) <- "double"
  for (outcome in c("log_dur", "log_dist")) {
    fit <- lm.fit(X, d[[outcome]])
    V <- cluster_vcov_ols(X, fit$residuals, d$cell)
    se <- if (is.null(V)) NA_real_ else sqrt(max(diag(V)["inside_after"], 0))
    coef <- fit$coefficients[["inside_after"]]
    lo <- coef - 1.96 * se; hi <- coef + 1.96 * se
    say(sprintf("   effort shift in %s: inside x after %+.3f [%+.3f, %+.3f]", outcome, coef, lo, hi))
  }
}

holm <- function(pvalues) {
  p <- vapply(pvalues, function(x) if (is.na(x)) 1 else x, numeric(1))
  o <- order(p)
  adj <- numeric(length(p))
  run <- 0
  for (i in seq_along(o)) {
    run <- max(run, min(1, (length(o) - i + 1) * p[o[i]]))
    adj[o[i]] <- run
  }
  names(adj) <- names(p)
  adj
}

.EST <- NULL
.CONF <- list()

add_est <- function(name, e) {
  .CONF[[name]] <<- e
  .EST <<- rbind(.EST, data.table(
    test = name, term = e$term, est = e$coef, lo = e$lo, hi = e$hi,
    OR = if (e$term == "rho" || !is.finite(e$coef)) NA_real_ else exp(e$coef),
    p = e$p, n = e$n, fires = e$fires, estimable = estimable(e)))
  invisible(e)
}

run <- function() {
  outdir <- dir_out("fire_ebd")
  .LOG_FILE <<- file.path(outdir, "ebd_run_log.txt")
  cat("", file = .LOG_FILE)
  .EST <<- NULL
  .CONF <<- list()

  say("EBD analysis in ", outdir)
  fires <- load_fires()
  geoms <- fire_geometries()
  t0 <- Sys.time()

  within_5km <- checklist_table(5, fires)

  # sanity check: how many events actually link back to GBIF
  raw_events <- fread(file.path(PROC, "fire_ebd", "checklists_ebd.csv"),
                      select = "SAMPLING EVENT IDENTIFIER", showProgress = FALSE)
  known <- unique(c(within_5km$event, raw_events[["SAMPLING EVENT IDENTIFIER"]]))
  earlier <- fread(file.path(PROC, "fire_h3h4", "checklists.csv"), select = "event")
  say(sprintf("\nLinkage: %.1f%% of the %d earlier H3 checklists are in this extract (need >= 80%%)",
              100 * mean(earlier$event %in% known), nrow(earlier)))

  within_5km[, matched_ring := in_matched_ring(within_5km)]
  e1_sample <- within_5km[zone == "inside" | matched_ring]
  n_ring <- within_5km[zone == "ring", .N]
  say(sprintf("   E1 sample: %d inside, %d of %d ring checklists in the matched ring",
              e1_sample[zone == "inside", .N], within_5km[, sum(matched_ring)], n_ring))

  say("\nControls (fire-level detection-rate BACI, matched ring)")
  positive <- control_contrast(e1_sample, "bbwo")
  negative <- control_contrast(e1_sample, "water")
  say(sprintf("   Black-backed Woodpecker (should rise): median %+.3f [%+.3f, %+.3f], %d fires",
              positive[1], positive[2], positive[3], as.integer(positive[4])))
  say(sprintf("   waterbirds (should not move): median %+.3f [%+.3f, %+.3f], %d fires",
              negative[1], negative[2], negative[3], as.integer(negative[4])))
  positive_ok <- positive[2] > 0
  negative_ok <- negative[2] <= 0 && negative[3] >= 0
  say(sprintf("   positive control %s, negative control %s",
              if (positive_ok) "passes" else "FAILS", if (negative_ok) "passes" else "FAILS"))

  say("\nE1: burn vs ring, with effort")
  for (group in c("open", "canopy")) {
    add_est(paste("E1", group),
            report(sprintf("%s, matched ring", group), fit_e1(e1_sample, group), "inside_after"))
    report(sprintf("%s, whole ring (secondary)", group), fit_e1(within_5km, group), "inside_after")
  }

  say("\nE4: dose at fire level (H2), with effort: Spearman of fire contrast vs high-severity share")
  e4_big_enough <- TRUE
  e4_tables <- list()
  for (group in c("open", "canopy")) {
    res <- fit_e4(e1_sample, group, fires, geoms)
    est <- res$est
    add_est(paste("E4", group), est)
    say(sprintf("   %s: rho %+.2f [%+.2f, %+.2f], p = %s (%d fires)",
                group, est$coef, est$lo, est$hi,
                if (is.finite(est$p)) sprintf("%.2g", est$p) else "nan", est$fires))
    e4_tables[[group]] <- res$contrasts
    e4_big_enough <- e4_big_enough && est$fires >= 30
  }
  if (!e4_big_enough) say("   fewer than 30 fires for at least one group: E4 inconclusive")

  inside_1km <- checklist_table(1, fires)[zone == "inside"]
  e2_sample <- add_severity(inside_1km, fires, window = 3)
  say("\nE2: local severity with effort (270 m, travelling <= 1 km)")
  for (group in c("open", "canopy")) {
    add_est(paste("E2", group), report(group, fit_e2(e2_sample, group), "high_after"))
  }

  birded_both <- e2_sample[, .(nper = uniqueN(period)), by = block][nper == 2, block]
  e3_sample <- e2_sample[block %chin% birded_both]
  n_fires <- uniqueN(e3_sample$fire_id)
  n_high_after <- e3_sample[period == "after" & sev == "high", .N]
  say(sprintf("\nE3: places birded before and after (%d checklists, %d fires, %d after-fire checklists at high severity)",
              nrow(e3_sample), n_fires, n_high_after))
  e3_big_enough <- n_fires >= 30 && n_high_after >= 100
  if (e3_big_enough) {
    add_est("E3-A open", report("model A, open", fit_e2(e3_sample, "open"), "high_after"))
    add_est("E3-B open", report("model B (observer effects), open",
                                fit_e2(e3_sample, "open", observer_effects = TRUE), "high_after"))
    report("model A, canopy (reported only)", fit_e2(e3_sample, "canopy"), "high_after")
  } else {
    say("   too few fires or high-severity checklists: E3 inconclusive")
  }

  say("\nVerdicts")
  for (name in names(.CONF)) {
    if (!estimable(.CONF[[name]])) say(sprintf("   %s not estimable: inconclusive, not a failure", name))
  }
  if (!positive_ok) say("   positive control failed: E1-E4 inconclusive (pipeline suspect)")

  holds <- function(name, direction) {
    e <- .CONF[[name]]
    if (direction > 0) e$lo > 0 else e$hi < 0
  }
  verdict <- function(name, direction) {
    if (!estimable(.CONF[[name]])) return("inconclusive (not estimable)")
    if (holds(name, direction)) "holds" else "fails"
  }
  adjusted <- holm(setNames(lapply(.CONF, `[[`, "p"), names(.CONF)))
  for (test in c("E1", "E2")) {
    extra <- ""
    if (test == "E2" && adjusted[[paste(test, "canopy")]] >= 0.05) extra <- " (canopy not after Holm)"
    say(sprintf("   %s: open %s, canopy %s%s", test, verdict(paste(test, "open"), 1),
                verdict(paste(test, "canopy"), -1), extra))
  }
  if (e4_big_enough) {
    say(sprintf("   E4: open %s, canopy %s", verdict("E4 open", 1), verdict("E4 canopy", -1)))
  }
  if (e3_big_enough) {
    a <- verdict("E3-A open", 1); b <- verdict("E3-B open", 1)
    if (startsWith(a, "inconclusive")) {
      say("   E3: inconclusive (model A not estimable)")
    } else if (a == "fails") {
      say("   E3: H3 is an association across places, not within them")
    } else if (b == "holds") {
      say("   E3: H3 holds within places and within observers")
    } else if (b == "fails") {
      say("   E3: holds within places but not within observers (observer composition)")
    } else {
      say("   E3: holds within places; within observers inconclusive (model B not estimable)")
    }
  }
  say(sprintf("   Holm-adjusted p: %s",
              paste(sprintf("%s = %.4g", names(adjusted), adjusted), collapse = ", ")))

  say("\nExploratory (no rules)")
  for (w in list(c(1, "90 m"), c(5, "450 m"))) {
    report(sprintf("E2 open at %s", w[2]),
           fit_e2(add_severity(inside_1km, fires, window = as.integer(w[1])), "open"), "high_after")
  }
  report("E2 open, era-specific thresholds",
         fit_e2(add_severity(inside_1km, fires, window = 3, era_thresholds = TRUE), "open"),
         "high_after")
  inside_5km <- within_5km[zone == "inside"]
  report("E2 open, travelling <= 5 km",
         fit_e2(add_severity(inside_5km, fires, window = 3), "open"), "high_after")
  effort_shift(within_5km)

  fwrite(.EST, file.path(outdir, "ebd_estimates.csv"))
  for (group in names(e4_tables)) {
    if (nrow(e4_tables[[group]])) {
      fwrite(e4_tables[[group]], file.path(outdir, sprintf("ebd_fire_contrasts_%s.csv", group)))
    }
  }
  say(sprintf("\nelapsed %.1f s; wrote %s", as.numeric(difftime(Sys.time(), t0, units = "secs")),
              file.path(outdir, "ebd_estimates.csv")))
}

cmd_E1 <- function() {
  fires <- load_fires()
  within_5km <- checklist_table(5, fires)
  within_5km[, matched_ring := in_matched_ring(within_5km)]
  e1_sample <- within_5km[zone == "inside" | matched_ring]
  say(sprintf("   E1 sample: %d inside, %d of %d ring checklists in the matched ring",
              e1_sample[zone == "inside", .N], within_5km[, sum(matched_ring)],
              within_5km[zone == "ring", .N]))
  say("\nControls (fire-level detection-rate BACI, matched ring)")
  for (ctl in list(c("bbwo", "Black-backed Woodpecker (should rise)"),
                   c("water", "waterbirds (should not move)"))) {
    cc <- control_contrast(e1_sample, ctl[1])
    say(sprintf("   %s: median %+.3f [%+.3f, %+.3f], %d fires", ctl[2], cc[1], cc[2], cc[3],
                as.integer(cc[4])))
  }
  for (group in c("open", "canopy")) {
    report(sprintf("%s, matched ring", group), fit_e1(e1_sample, group), "inside_after")
    report(sprintf("%s, whole ring (secondary)", group), fit_e1(within_5km, group), "inside_after")
  }
}

cmd_E2 <- function() {
  fires <- load_fires()
  inside_1km <- checklist_table(1, fires)[zone == "inside"]
  e2 <- add_severity(inside_1km, fires, window = 3)
  say(sprintf("   E2 sample: %d checklists, %d fires, %d high-severity after-fire checklists",
              nrow(e2), uniqueN(e2$fire_id), e2[period == "after" & sev == "high", .N]))
  for (group in c("open", "canopy")) {
    report(group, fit_e2(e2, group), "high_after")
  }
}

cmd_E3 <- function() {
  fires <- load_fires()
  inside_1km <- checklist_table(1, fires)[zone == "inside"]
  e2 <- add_severity(inside_1km, fires, window = 3)
  birded_both <- e2[, .(nper = uniqueN(period)), by = block][nper == 2, block]
  e3 <- e2[block %chin% birded_both]
  say(sprintf("   E3 sample: %d checklists, %d fires, %d high-severity after-fire checklists",
              nrow(e3), uniqueN(e3$fire_id), e3[period == "after" & sev == "high", .N]))
  report("model A, open", fit_e2(e3, "open"), "high_after")
  report("model B (observer effects), open",
         fit_e2(e3, "open", observer_effects = TRUE), "high_after")
  report("model A, canopy (reported only)", fit_e2(e3, "canopy"), "high_after")
}

cmd_E4 <- function() {
  fires <- load_fires(); geoms <- fire_geometries()
  within_5km <- checklist_table(5, fires)
  within_5km[, matched_ring := in_matched_ring(within_5km)]
  e1_sample <- within_5km[zone == "inside" | matched_ring]
  for (group in c("open", "canopy")) {
    res <- fit_e4(e1_sample, group, fires, geoms)
    est <- res$est
    say(sprintf("   %s: rho %+.2f [%+.2f, %+.2f], p = %s (%d fires)",
                group, est$coef, est$lo, est$hi,
                if (is.finite(est$p)) sprintf("%.2g", est$p) else "nan", est$fires))
    if (nrow(res$contrasts)) {
      fwrite(res$contrasts, file.path(dir_out("fire_ebd"),
                                      sprintf("ebd_fire_contrasts_%s.csv", group)))
    }
  }
}

simulated_checklists <- function(with_severity_effects) {
  set.seed(11)
  rows <- list()
  for (fire in 0:59) {
    for (zone in c("inside", "ring")) {
      for (period in c("before", "after")) {
        for (k in 1:120) {
          sev <- if (zone == "inside") sample(c("low", "moderate", "high"), 1) else NA_character_
          duration <- runif(1, 5, 300)
          observer <- sample.int(400, 1) - 1
          logit <- -1.2 + 0.4 * log(duration / 60) + 0.002 * observer
          if (zone == "inside" && period == "after") logit <- logit + 0.8
          if (with_severity_effects && !is.na(sev) && sev == "high") {
            logit <- logit + 0.3 + if (period == "after") 1.0 else 0
          }
          rows[[length(rows) + 1L]] <- data.table(
            fire_id = paste0("F", fire), zone = zone, period = period,
            cell = paste0("c", fire %/% 2), sev = sev, observer = paste0("o", observer),
            open = as.numeric(runif(1) < 1 / (1 + exp(-logit))),
            log_dur = log(duration), log_dist = runif(1, 0, 1.5),
            travelling = as.numeric(runif(1) < 0.6), log_obs = 0,
            h_8_11 = as.numeric(runif(1) < 0.3), h_11 = as.numeric(runif(1) < 0.2),
            doy_z = rnorm(1), richness = sample.int(37, 1) + 2)
        }
      }
    }
  }
  d <- rbindlist(rows)
  d[, doy_z2 := doy_z^2]
  d[, log_rich := log(richness)]
  d[, after := as.numeric(period == "after")]
  d[, inside := as.numeric(zone == "inside")]
  d[]
}

selftest <- function() {
  d <- simulated_checklists(FALSE)
  e1 <- fit_e1(d, "open")
  b1 <- unname(e1$coef["inside_after"])
  cat(sprintf("E1: planted inside x after +0.8, estimated %+.2f\n", b1))
  inside <- simulated_checklists(TRUE)[zone == "inside"]
  e2 <- fit_e2(inside, "open")
  e2o <- fit_e2(inside, "open", observer_effects = TRUE)
  b2 <- unname(e2$coef["high_after"])
  b2o <- unname(e2o$coef["high_after"])
  cat(sprintf("E2: planted high x after +1.0, estimated %+.2f (%+.2f with observer effects)\n", b2, b2o))
  ok <- abs(b1 - 0.8) < 0.25 && abs(b2 - 1.0) < 0.3 && abs(b2o - 1.0) < 0.3
  cat("self-test", if (ok) "passes" else "FAILS", "\n")
  invisible(ok)
}

if (sys.nframe() == 0L) {
  args <- commandArgs(TRUE)
  if (!length(args)) stop("usage: ebd.R run|E1|E2|E3|E4|selftest")
  switch(args[1],
         run = run(),
         E1 = cmd_E1(),
         E2 = cmd_E2(),
         E3 = cmd_E3(),
         E4 = cmd_E4(),
         selftest = selftest(),
         stop("unknown command: ", args[1]))
}
