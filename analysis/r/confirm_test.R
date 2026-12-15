# 2020-2022 confirmation tests (H1, H2, placebos). was a pile of 3-liners from testing, merged into one script with DeepSeek. the header still said python, it's R now.

here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])))
source(file.path(here, "common.R"))

GROUPS <- list(
  canopy = c(2484591, 9581157, 2484879, 6092651, 2482800),
  open = c(2490935, 2490936, 5231459, 5230861, 5229743),
  woodpecker = c(2477774, 9543753, 9192501),
  water = c(9761484, 5232437, 9537647, 2481798, 2475472)
)
NAMES <- c(
  "2484591" = "GCKI", "9581157" = "BRCR", "2484879" = "RBNU", "6092651" = "TOWA", "2482800" = "HAFL",
  "2490935" = "MOBL", "2490936" = "WEBL", "5231459" = "HOWR", "5230861" = "LAZB", "5229743" = "OSFL",
  "2477774" = "BBWO", "9543753" = "ATTW", "9192501" = "HAWO"
)
EPS <- 0.5

read_fire_props <- function(dir) {
  fc <- fromJSON(file.path(PROC, dir, "fires.geojson"), simplifyVector = FALSE)
  setNames(lapply(fc$features, `[[`, "properties"),
           vapply(fc$features, function(f) f$properties$fire_id, character(1)))
}

load_confirm <- function() {
  fires <- read_fire_props("fire_confirm")
  x <- stream_in(file(file.path(PROC, "fire_confirm", "birds_full.jsonl")),
                 simplifyDataFrame = FALSE, verbose = FALSE)
  rows <- lapply(x, function(r) {
    sp <- r$species
    rec <- list(fire_id = r$fire_id, geom = r$geom, year = as.integer(r$year), all = as.integer(r$all))
    for (g in names(GROUPS)) {
      rec[[g]] <- sum(vapply(GROUPS[[g]], function(k) as.numeric(sp[[as.character(k)]] %||% 0), numeric(1)))
    }
    for (k in names(NAMES)) {
      rec[[NAMES[[k]]]] <- as.numeric(sp[[k]] %||% 0)
    }
    as.data.table(rec)
  })
  b <- rbindlist(rows)
  b <- unique(b, by = c("fire_id", "geom", "year"))
  b[, ref := all - canopy - open - woodpecker]
  list(fires = fires, b = b)
}

cells <- function(b, fires, split) {
  b <- copy(b)
  b[, when := mapply(split, year, vapply(fire_id, function(f) as.integer(fires[[f]]$year), integer(1)))]
  b <- b[!is.na(when)]
  num <- setdiff(names(b), c("fire_id", "geom", "year", "when"))
  s <- b[, lapply(.SD, sum), by = .(fire_id, geom, when), .SDcols = num]

  out <- vector("list", uniqueN(s$fire_id))
  names(out) <- unique(s$fire_id)
  for (fid in names(out)) {
    d <- s[fire_id == fid]
    rec <- list(fire_id = fid)
    for (v in num) {
      gv <- function(g, w) {
        z <- d[geom == g & when == w][[v]]
        if (length(z)) as.numeric(z) else 0
      }
      rec[[paste(v, "in", "before", sep = "_")]] <- gv("inside", "before")
      rec[[paste(v, "in", "after", sep = "_")]] <- gv("inside", "after")
      rec[[paste(v, "ring", "before", sep = "_")]] <- gv("buf10", "before") - gv("buf2", "before")
      rec[[paste(v, "ring", "after", sep = "_")]] <- gv("buf10", "after") - gv("buf2", "after")
    }
    out[[fid]] <- as.data.table(rec)
  }
  rbindlist(out)
}

delta <- function(c, g, ref = "ref") {
  ls <- function(wh, t) {
    log((c[[paste(g, wh, t, sep = "_")]] + EPS) / (c[[paste(ref, wh, t, sep = "_")]] + EPS))
  }
  (ls("in", "after") - ls("in", "before")) - (ls("ring", "after") - ls("ring", "before"))
}

enough <- function(c, var, n) {
  c[[paste(var, "in", "before", sep = "_")]] >= n &
    c[[paste(var, "in", "after", sep = "_")]] >= n &
    c[[paste(var, "ring", "before", sep = "_")]] >= n &
    c[[paste(var, "ring", "after", sep = "_")]] >= n
}

cluster_ci <- function(v, fires, n = 2000) {
  ok <- !is.na(v)
  v <- v[ok]
  fids <- names(v)
  cl <- vapply(fids, function(f) cell_of(fires[[f]]$latitude, fires[[f]]$longitude), character(1))
  ug <- unique(cl)
  idx <- split(seq_along(cl), cl)
  set.seed(20201)
  bs <- replicate(n, {
    pick <- unlist(idx[sample(ug, length(ug), replace = TRUE)], use.names = FALSE)
    median(v[pick])
  })
  c(median(v), quantile(bs, c(0.025, 0.975), names = FALSE), length(v), length(ug))
}

fmt <- function(t) {
  sprintf("%+.3f (95%% %+.3f to %+.3f), fires %d, clusters %d", t[1], t[2], t[3], t[4], t[5])
}

main <- function() {
  l <- load_confirm()
  fires <- l$fires; b <- l$b
  excl <- fread(file.path(PROC, "fire_confirm", "exclusions.csv"))
  cat(sprintf("fires listed %d; excluded by overlap rules %d; kept %d\n",
              nrow(excl), sum(!excl$kept), sum(excl$kept)))

  full <- cells(b, fires, function(y, fy) if (y < fy) "before" else "after")
  full <- full[fire_id %in% excl[kept == TRUE]$fire_id]
  ev <- full[enough(full, "all", 100)]
  cat(sprintf("evaluable fires (>= 100 records per cell): %d of %d kept fires with counts\n", nrow(ev), nrow(full)))
  if (nrow(ev) < 30) cat("SAMPLE RULE: fewer than 30 evaluable fires -> confirmation INCONCLUSIVE\n")

  can_ok <- ev[[("canopy_in_before")]] >= 5 & ev[[("canopy_ring_before")]] >= 5
  d_open <- setNames(delta(ev, "open"), ev$fire_id)
  d_can <- setNames(delta(ev[can_ok], "canopy"), ev$fire_id[can_ok])
  r_open <- cluster_ci(d_open, fires)
  r_can <- cluster_ci(d_can, fires)
  open_pass <- r_open[2] > 0
  can_pass <- r_can[3] < 0
  cat(sprintf("\nH1 open:   %s -> %s\n", fmt(r_open), if (open_pass) "pass" else "fail"))
  cat(sprintf("H1 canopy: %s -> %s\n", fmt(r_can), if (can_pass) "pass" else "fail"))

  pl <- cells(b, fires, function(y, fy) {
    if (y %in% (fy - 4):(fy - 3)) "before" else if (y %in% (fy - 2):(fy - 1)) "after" else NA
  })
  pl <- pl[enough(pl, "all", 50)]
  plo <- pl[fire_id %in% ev$fire_id]
  v1_open <- cluster_ci(setNames(delta(plo, "open"), plo$fire_id), fires)
  plc <- pl[fire_id %in% names(d_can)]
  v1_can <- if (nrow(plc) >= 3) cluster_ci(setNames(delta(plc, "canopy"), plc$fire_id), fires) else c(NA, NA, NA, nrow(plc), 0)
  v1_open_ok <- !(v1_open[2] > 0)
  v1_can_ok <- !(v1_can[3] < 0)
  cat(sprintf("\nV1 placebo open:   %s -> %s\n", fmt(v1_open), if (v1_open_ok) "ok" else "FAILS (pre-trend in the effect direction)"))
  cat(sprintf("V1 placebo canopy: %s -> %s\n", fmt(v1_can), if (v1_can_ok) "ok" else "FAILS (pre-trend in the effect direction)"))

  w_ok <- ev[["water_in_before"]] >= 5 & ev[["water_ring_before"]] >= 5
  if (sum(w_ok) >= 15) {
    v2 <- cluster_ci(setNames(delta(ev[w_ok], "water"), ev$fire_id[w_ok]), fires)
    v2_ok <- v2[2] <= 0 && 0 <= v2[3]
    cat(sprintf("V2 waterbirds:     %s -> %s\n", fmt(v2), if (v2_ok) "ok" else "FAILS (control moved)"))
  } else {
    v2_ok <- NA
    cat(sprintf("V2 waterbirds: only %d fires with enough waterbird records -> not evaluable, reported only\n", sum(w_ok)))
    if (sum(w_ok) >= 3) cat(sprintf("   %s\n", fmt(cluster_ci(setNames(delta(ev[w_ok], "water"), ev$fire_id[w_ok]), fires))))
  }

  gates <- v1_open_ok && v1_can_ok && !isFALSE(v2_ok)
  verdict <- if (nrow(ev) < 30) {
    "INCONCLUSIVE (sample rule)"
  } else if (open_pass && can_pass && gates) {
    "H1 CONFIRMED"
  } else if (open_pass && v1_open_ok && !isFALSE(v2_ok)) {
    paste0("OPEN-COUNTRY INCREASE CONFIRMED, CANOPY NOT", if (!v1_can_ok) " (canopy pre-trend gate failed)" else "")
  } else if (!gates) {
    "INCONCLUSIVE (validity gate failed)"
  } else {
    "H1 NOT CONFIRMED"
  }
  cat(sprintf("\nH1 VERDICT: %s\n", verdict))

  sev <- unique(fread(file.path(PROC, "fire_confirm", "fire_severity.csv")), by = "fire_id")
  for (name in c("open", "canopy")) {
    d <- if (name == "open") d_open else d_can
    m <- data.table(fire_id = names(d), d = as.numeric(d))
    m <- merge(m, sev[, .(fire_id, high_share)], by = "fire_id")
    m <- m[!is.na(d) & !is.na(high_share)]
    rho <- cor(m$d, m$high_share, method = "spearman")
    bs <- replicate(2000, {
      z <- m[sample(nrow(m), nrow(m), replace = TRUE)]
      cor(z$d, z$high_share, method = "spearman")
    })
    ci <- quantile(bs, c(0.025, 0.975), na.rm = TRUE, names = FALSE)
    ok <- if (name == "open") ci[1] > 0 else ci[2] < 0
    cat(sprintf("H2 %s: Spearman with high-severity share %+.2f (95%% %+.2f to %+.2f), fires %d -> %s\n",
                name, rho, ci[1], ci[2], nrow(m), if (ok) "supported" else "not supported"))
  }

  early <- cells(b, fires, function(y, fy) if (y < fy) "before" else if (y >= fy + 1 && y <= fy + 2) "after" else NA)
  late <- cells(b, fires, function(y, fy) if (y < fy) "before" else if (y >= fy + 3) "after" else NA)
  ids <- names(d_can)[vapply(names(d_can), function(f) as.integer(fires[[f]]$year) <= 2021, logical(1))]
  ids <- ids[ids %in% early$fire_id & ids %in% late$fire_id]
  ld <- delta(late[fire_id %in% ids], "canopy"); names(ld) <- late[fire_id %in% ids]$fire_id
  ed <- delta(early[fire_id %in% ids], "canopy"); names(ed) <- early[fire_id %in% ids]$fire_id
  diff <- ld[ids] - ed[ids]
  r3 <- cluster_ci(diff, fires)
  cat(sprintf("\nH3 canopy, years 3-5 minus years 1-2: %s -> %s\n", fmt(r3), if (r3[3] < 0) "supported" else "not supported"))

  cat("\nreported:\n")
  cat(sprintf("   pilot-style shares (all records as reference): open %s | canopy %s\n",
              fmt(cluster_ci(setNames(delta(ev, "open", "all"), ev$fire_id), fires)),
              fmt(cluster_ci(setNames(delta(ev[can_ok], "canopy", "all"), ev$fire_id[can_ok]), fires))))
  cat(sprintf("   woodpeckers: %s\n", fmt(cluster_ci(setNames(delta(ev, "woodpecker"), ev$fire_id), fires))))
  att <- log(ev[["all_in_after"]] / ev[["all_in_before"]]) - log(ev[["all_ring_after"]] / ev[["all_ring_before"]])
  cat(sprintf("   attention (inside/ring records, after vs before): %s\n",
              fmt(cluster_ci(setNames(att, ev$fire_id), fires))))
  cat("   species: ", paste(sprintf("%s %+.2f", NAMES, vapply(NAMES, function(n) median(delta(ev, n)), numeric(1))), collapse = "  "), "\n", sep = "")
  cat("   evaluable fires by year: ", paste(sprintf("%d: %d", as.integer(names(table(vapply(ev$fire_id, function(f) as.integer(fires[[f]]$year), integer(1))))), as.integer(table(vapply(ev$fire_id, function(f) as.integer(fires[[f]]$year), integer(1))))), collapse = ", "), "\n", sep = "")

  out <- dir_out("fire_confirm")
  fwrite(data.table(fire_id = ev$fire_id, open = as.numeric(d_open[match(ev$fire_id, names(d_open))]),
                    canopy = as.numeric(d_can[match(ev$fire_id, names(d_can))])),
         file.path(out, "confirm_deltas.csv"))
}

if (sys.nframe() == 0L) main()
