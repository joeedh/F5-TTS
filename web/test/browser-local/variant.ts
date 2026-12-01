// Plan 05: WEIGHT_VARIANT=<v> runs a local spec on build/webgpu/variants/<v>/, against the variant's own golden
// data (testdata/webgpu/variants/<v>/, make_golden.py --weights) where it has some, else the fp32 golden data.
import { existsSync, readdirSync } from "node:fs";
import { join } from "node:path";

const repo = join(import.meta.dirname, "../../..");
export const variant = process.env.WEIGHT_VARIANT || undefined;
const own = join(repo, "testdata/webgpu/variants", variant ?? "");
export const ownGolden = variant !== undefined && existsSync(own);
export const goldenDir = ownGolden ? own : join(repo, "testdata/webgpu");

/** Passed to the page with the runner's other options. */
export const variantRun = {
  variantUrl: variant && `/model/variants/${variant}/`,
  goldenBase: ownGolden ? `/testdata/webgpu/variants/${variant}` : undefined,
};

/** DIT_CASES, or every golden case except the tiny one. */
export const cases = (
  process.env.DIT_CASES?.split(",") ??
  readdirSync(goldenDir).filter((d) => d !== "tiny" && existsSync(join(goldenDir, d, "manifest.json")))
).filter((c) => c);

/** For test titles and file names: "", or the variant's name. */
export const tag = variant ? ` ${variant}${ownGolden ? "" : " (fp32 golden)"}` : "";
