// Plan 05 step 4: where a browser parity run gets its graphs and golden data. A weight variant with its own
// golden data (make_golden.py --weights) is compared with that; the others with the fp32 golden data.
import type { DiTOptions } from "../../src/dit";
import { checkFeatures, variantSources } from "../../src/weights/variant";
import { httpReader, type Reader } from "./case";

export interface VariantRun {
  /** Folder URL of a weight variant; replaces the graph URLs. */
  variantUrl?: string;
  /** Folder URL of the golden cases; tolerances.json always comes from /testdata/webgpu. */
  goldenBase?: string;
}

export function readers(run: VariantRun): { golden: Reader; tolerances: Reader } {
  return { golden: httpReader(run.goldenBase ?? "/testdata/webgpu"), tolerances: httpReader("/testdata/webgpu") };
}

/** The variant's text and step graphs, or the given URLs. */
export async function ditOptions(run: VariantRun, urls: { textUrl: string; stepUrl: string }): Promise<DiTOptions> {
  if (!run.variantUrl) return urls;
  const { info, sources } = await variantSources(run.variantUrl);
  await checkFeatures(info);
  return { text: sources.text, step: sources.step };
}
