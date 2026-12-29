args <- commandArgs(trailingOnly = TRUE)
load(args[1])
annotation <- data.frame(
  IlmnID = attr(Other, "rownames"),
  UCSC_RefGene_Name = Other@listData[["UCSC_RefGene_Name"]],
  UCSC_RefGene_Group = Other@listData[["UCSC_RefGene_Group"]],
  stringsAsFactors = FALSE,
  check.names = FALSE
)
write.csv(annotation, args[2], row.names = FALSE, na = "")
