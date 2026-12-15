# R version of H3 (local severity) + H4 (trait gradient). the python one is in the git, it had
# weird model bugs that are written up in test()

here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])))
source(file.path(here, "common.R"))

OPEN   <- c(2490935, 2490936, 5231459, 5230861, 5229743)
CANOPY <- c(2484591, 9581157, 2484879, 6092651, 2482800)
WOOD   <- c(2477774, 9543753, 9192501)
WATER  <- c(9761484, 5232437, 9537647, 2481798, 2475472)

# H3, local severity
test3 <- function() {
  c <- read_checklists()
  both <- c[, .(n = uniqueN(period)), by = fire_id]
  nf <- sum(both$n == 2)
  nh <- nrow(c[period == "after" & sev == "high"])
  cat(sprintf("H3 sample: fires with checklists in both periods %d; after-fire checklists in high-severity pixels %d\n", nf, nh))
  tab <- dcast(c[, .N, by = .(period, sev)], period ~ sev, value.var = "N", fill = 0)
  cat("   checklists by period and class:\n")
  print(tab, row.names = FALSE)

  sample_ok <- nf >= 30 && nh >= 200
  if (!sample_ok) cat("   SAMPLE RULE: inconclusive\n")

  pl <- copy(c[period == "before"])
  pl[, period := ifelse(year >= fire_year - 2, "after", "before")]

  for (outcome in c("open", "canopy")) {
    sign <- if (outcome == "open") 1 else -1
    r <- fit3(c, outcome)
    p <- fit3(pl, outcome)
    hi <- r$coef[term == "high_after"]
    ph <- p$coef[term == "high_after"]
    gate <- if (sign > 0) !(ph$lo > 0) else !(ph$hi < 0)
    passed <- if (sign > 0) hi$lo > 0 else hi$hi < 0
    verdict <- if (!sample_ok) "inconclusive (sample)" else if (!gate) "inconclusive (V3 placebo)" else if (passed) "supported" else "not supported"

    print_fit3(r, outcome)
    cat(sprintf("   V3 placebo high_after %s, checklists %d -> %s\n",
                fmt_ci(ph$est, ph$lo, ph$hi), p$n, if (gate) "ok" else "FAILS"))
    cat(sprintf("   -> %s\n", verdict))
  }
}

# H4, trait gradient
read_jsonl <- function(path) {
  stream_in(file(path), simplifyDataFrame = FALSE, verbose = FALSE)
}

h4_counts <- function() {
  rows <- list()
  for (src in c("fire_pilot", "fire_confirm")) {
    x <- read_jsonl(file.path(PROC, src, "birds_full.jsonl"))
    rows[[src]] <- rbindlist(lapply(x, function(r) {
      data.table(fire_id = r$fire_id, geom = r$geom, year = as.integer(r$year),
                 all = as.integer(r$all), species = list(r$species))
    }))
  }
  rbindlist(rows)
}

read_fires <- function() {
  fc <- fromJSON(file.path(PROC, "fire_h3h4", "fires.geojson"), simplifyVector = FALSE)
  setNames(lapply(fc$features, `[[`, "properties"),
           vapply(fc$features, function(f) f$properties$fire_id, character(1)))
}

species_names <- function() {
  sn <- fread(file.path(PROC, "fire_confirm", "species_names.csv"), header = FALSE)
  setNames(as.character(sn$V2[-1]), as.character(sn$V1[-1]))
}

traits <- function(keys) {
  nm <- species_names()
  cw <- fread(file.path(PROC, "fire_confirm", "avonet_crosswalk.csv"))
  cw_map <- setNames(cw$avonet, cw$gbif)
  av <- as.data.table(readxl::read_excel(
    file.path(ROOT, "data", "raw", "avonet", "AVONET_Supplementary_dataset_1.xlsx"),
    sheet = "AVONET2_eBird"
  ))
  av <- av[!duplicated(Species2)]
  t <- data.table(sp_key = as.character(keys), name = unname(nm[as.character(keys)]))
  t[, avonet := ifelse(name %in% names(cw_map), unname(cw_map[name]), name)]
  t <- merge(t,
             av[, .(Species2, Habitat, Habitat.Density, Trophic.Niche,
                    Primary.Lifestyle, Migration, Family2, Order2)],
             by.x = "avonet", by.y = "Species2", all.x = TRUE, sort = FALSE)
  t[match(as.character(keys), sp_key)]
}

species_deltas <- function(rows, props, keys) {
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
  D <- matrix(NA_real_, nrow = length(fids), ncol = length(keys_chr),
              dimnames = list(fids, keys_chr))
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
    }
  }
  Dt <- as.data.table(D)
  Dt[, fire_id := rownames(D)]
  setcolorder(Dt, c("fire_id", setdiff(names(Dt), "fire_id")))
  Dt
}

h4_core <- function(D, species) {
  species <- intersect(as.character(species), names(D))
  med <- function(k) {
    x <- D[[k]]
    if (all(is.na(x))) NA_real_ else median(x, na.rm = TRUE)
  }
  resp <- vapply(species, med, numeric(1))
  n <- vapply(species, function(k) sum(!is.na(D[[k]])), integer(1))
  keep <- n >= 8
  list(resp = resp[keep], n = n[keep], species = species[keep])
}

test4 <- function() {
  props <- read_fires()
  rows <- h4_counts()
  excl <- as.character(c(OPEN, CANOPY, WOOD, WATER))
  keys <- setdiff(names(species_names()), excl)

  D <- species_deltas(rows, props, keys)
  t <- traits(keys)
  core <- h4_core(D, keys)
  tt <- t[match(core$species, sp_key)]
  ok <- !is.na(tt$Habitat.Density)

  rho <- spearman(core$resp[ok], tt$Habitat.Density[ok])

  cells <- vapply(D$fire_id, function(f) {
    cell_of(props[[f]]$latitude, props[[f]]$longitude)
  }, character(1))
  uc <- unique(cells)
  idx <- split(seq_along(cells), cells)
  set.seed(3434)
  bs <- numeric(2000)
  for (b in seq_len(2000)) {
    pick <- unlist(idx[sample(uc, length(uc), replace = TRUE)], use.names = FALSE)
    Db <- D[pick]
    rb <- vapply(core$species, function(k) {
      x <- Db[[k]]
      if (all(is.na(x))) NA_real_ else median(x, na.rm = TRUE)
    }, numeric(1))
    good <- !is.na(rb) & ok
    bs[b] <- spearman(rb[good], tt$Habitat.Density[good])
  }
  ci <- pct_ci(bs)

  cat(sprintf("H4: species %d (of %d candidates; at least 8 fires each), fires %d\n",
              sum(ok), length(keys), nrow(D)))
  cat(sprintf("   Spearman species response vs Habitat.Density %s -> %s\n",
              fmt_ci(rho, ci[1], ci[2]), if (ci[1] > 0) "PASS" else "FAIL"))

  med_by <- tapply(core$resp[ok], tt$Habitat.Density[ok], median)
  n_by <- table(tt$Habitat.Density[ok])
  cat("   median response by Habitat.Density: ",
      paste(sprintf("%s: %+.3f", names(med_by), as.numeric(med_by)), collapse = ", "),
      " | species per class ",
      paste(sprintf("%s: %d", names(n_by), as.integer(n_by)), collapse = ", "), "\n", sep = "")

  for (col in c("Trophic.Niche", "Primary.Lifestyle", "Migration")) {
    grp <- tt[[col]]
    keep <- !is.na(grp)
    tab <- split(core$resp[keep], grp[keep])
    tab <- tab[lengths(tab) >= 5]
    if (length(tab) >= 2) {
      kt <- kruskal.test(tab)
      cat(sprintf("   %s: Kruskal-Wallis p = %.3f; medians %s\n", col, kt$p.value,
                  paste(sprintf("%s: %+.3f", names(tab), vapply(tab, median, numeric(1))), collapse = ", ")))
    }
  }

  nw <- ok & !(tt$Habitat %in% c("Wetland", "Marine"))
  cat(sprintf("   without wetland and marine species (%d): Spearman %+.3f\n",
              sum(nw), spearman(core$resp[nw], tt$Habitat.Density[nw])))

  s <- data.table(sp_key = core$species, name = tt$name, response = core$resp,
                  fires = core$n, density = tt$Habitat.Density, habitat = tt$Habitat)
  setorder(s, response)
  out <- dir_out("fire_h3h4")
  fwrite(s, file.path(out, "h4_species.csv"))
  cat("   strongest declines:", paste(sprintf("%s %+.2f", head(s$name, 8), head(s$response, 8)), collapse = "; "), "\n")
  cat("   strongest increases:", paste(sprintf("%s %+.2f", rev(tail(s$name, 8)), rev(tail(s$response, 8))), collapse = "; "), "\n")
}

if (sys.nframe() == 0L) {
  args <- commandArgs(TRUE)
  if (!length(args)) stop("usage: h3h4.R test3|test4")
  switch(args[1],
         test3 = test3(),
         test4 = test4(),
         stop("unknown command: ", args[1]))
}
