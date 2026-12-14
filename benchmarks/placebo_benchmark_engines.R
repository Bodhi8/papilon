#   Copyright 2024 - 2026 Brian Curry / Vector1 Research
#   Licensed under the Apache License, Version 2.0. See LICENSE.
# GeoLift 2.7.5 (augsynth, model "none", fixed effects) and CausalImpact 1.4.1 defaults on placebo rows lo..hi
args <- commandArgs(TRUE); lo <- as.integer(args[1]); hi <- as.integer(args[2]); outf <- file.path(Sys.getenv("PLACEBO_BENCHMARK_DATA", "benchmarks/placebo_benchmark_data"), "bench", args[3])
# needs GeoLift (github.com/facebookincubator/GeoLift-Legacy), augsynth (github.com/ebenmichael/augsynth), CausalImpact
suppressMessages({library(GeoLift); library(CausalImpact); library(zoo)})
B <- file.path(Sys.getenv("PLACEBO_BENCHMARK_DATA", "benchmarks/placebo_benchmark_data"), "bench")
kp <- read.csv(file.path(B,"kpis.csv")); sp <- read.csv(file.path(B,"specs.csv"), stringsAsFactors=FALSE)
panels <- lapply(kp$idx, function(i) as.matrix(read.csv(file.path(B, sprintf("panel_%d.csv", i)), check.names=FALSE)))
names(panels) <- kp$kpi
est_geolift <- function(Y, tr, end, L) {
  Y <- Y[1:end, , drop=FALSE]; G <- ncol(Y)
  long <- data.frame(location=rep(sprintf("g%03d",1:G), each=end), time=rep(1:end, G), Y=as.vector(Y))
  r <- GeoLift:::ASCMExecution(data=long, treatment_locations=sprintf("g%03d",tr), treatment_start_time=end-L+1,
                               treatment_end_time=end, model="none", fixed_effects=TRUE)
  a <- r$augsynth_model; loc <- which(a$data$trt==1)
  pred <- predict(a, att=FALSE)[(end-L+1):end]
  100*(sum(colMeans(a$data$y[loc, , drop=FALSE])) - sum(pred))/abs(sum(pred))
}
est_ci <- function(Y, tr, end, L) {
  Y <- Y[1:end, , drop=FALSE]; y <- rowSums(Y[, tr, drop=FALSE]); X <- Y[, -tr, drop=FALSE]
  im <- CausalImpact(zoo(cbind(y, X)), c(1, end-L), c(end-L+1, end)); 100*im$summary["Cumulative","RelEffect"]
}
done <- c(); for (f in list.files(B, "^r_results.*csv$", full.names=TRUE)) done <- c(done, read.csv(f)$row)
if (!file.exists(outf)) write("row,geolift,causalimpact", outf)
set.seed(1)
for (j in setdiff(lo:hi, done)) {
  s <- sp[j,]; tr <- as.integer(strsplit(s$treated," ")[[1]])+1; Y <- panels[[s$kpi]]
  g <- tryCatch(est_geolift(Y, tr, s$end, s$L), error=function(e) NA)
  ci <- tryCatch(est_ci(Y, tr, s$end, s$L), error=function(e) NA)
  write(sprintf("%d,%.6f,%.6f", j, g, ci), outf, append=TRUE)
}
