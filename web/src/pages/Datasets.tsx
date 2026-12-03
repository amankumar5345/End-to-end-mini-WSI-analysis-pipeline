import { useState } from "react";
import { Badge, Callout, Card, DataTable, Explain, KV, PageHead, Skeleton, Tabs, Term } from "../components/ui";
import { fmtInt, fmtNum, fmtPct } from "../lib/format";
import { useResults } from "../lib/hooks";

const SPLIT_COLORS: Record<string, string> = { train: "var(--accent)", val: "#0891b2", test: "#d97706" };

export function DatasetsPage() {
  const { data, loading } = useResults();
  const [tab, setTab] = useState<"camelyon" | "openslide" | "synthetic">("camelyon");
  const cam = data?.camelyon16;
  const splits: any[] = cam?.splits ?? [];
  const M = cam?.metrics;
  const survey: any[] = data?.survey?.rows ?? [];
  return (
    <>
      <PageHead
        eyebrow="Resources"
        title="Dataset explorer"
        lede={
          <Explain
            simple="Three very different kinds of images are used in this project. Only one of them has expert labels and was used to train and test the model."
            technical="CAMELYON16 (labelled, used for training/evaluation), OpenSlide test slides (unlabelled, used to exercise preprocessing and inference) and a seeded synthetic texture set (code-path smoke tests only)."
          />
        }
      />
      <Tabs
        label="Datasets"
        value={tab}
        onChange={setTab}
        tabs={[
          { id: "camelyon", label: "CAMELYON16 subset" },
          { id: "openslide", label: "OpenSlide samples" },
          { id: "synthetic", label: "Synthetic smoke set" },
        ]}
      />
      <div className="tab-panel stack-lg" key={tab}>
        {tab === "camelyon" && (
          <>
            <div className="grid cols-2" style={{ alignItems: "start" }}>
              <Card title="What it is" action={<Badge tone="success">Labelled · real</Badge>}>
                <div className="prose">
                  <p>
                    CAMELYON16 is a public research challenge dataset of <Term term="WSI">whole slide images</Term> of lymph-node sections from breast-cancer patients, stained with H&amp;E (haematoxylin and eosin) and collected at two Dutch medical centres.
                  </p>
                  <p>
                    Each slide is labelled <strong>normal</strong> (no metastasis) or <strong>tumour</strong> (contains metastatic tissue). Tumour slides come with XML files in which pathologists outlined the metastatic regions as polygons.
                  </p>
                  <p>
                    This project turned those outlines into patch labels: a patch is <em>tumour</em> if at least 50% of it lies inside an outline, <em>normal</em> if it touches none, and ambiguous patches in between are dropped.
                  </p>
                </div>
              </Card>
              <Card title="What was used here">
                <KV
                  items={[
                    ["Slides used", `${splits.length || 12} of ~400 (6 normal, 6 tumour)`],
                    ["Source data size", "≈ 9.96 GB (reported)"],
                    ["Labelled patches", "8,309 (reported in docs/experiments.md)"],
                    ["Validation patches", M ? `${fmtInt(M.val.n)} (${fmtInt(M.val.confusion.tp + M.val.confusion.fn)} tumour)` : "—"],
                    ["Held-out test patches", M ? `${fmtInt(M.test.n)} (${fmtInt(M.test.confusion.tp + M.test.confusion.fn)} tumour)` : "—"],
                    ["Patch size", "256 px at ≈0.5 µm/px (level 1)"],
                    ["License", "CC0 1.0 (public AWS mirror)"],
                    ["In Git?", "No — data/ is gitignored"],
                  ]}
                />
              </Card>
            </div>
            <Card title="Slide-level split" sub="results/camelyon16_splits.csv — every slide is in exactly one set">
              {loading ? (
                <Skeleton h={80} />
              ) : (
                <>
                  <div className="split-bar">
                    {(["train", "val", "test"] as const).map((s) => {
                      const n = splits.filter((r) => r.split === s).length;
                      return (
                        <div key={s} style={{ flex: n, background: SPLIT_COLORS[s] }}>
                          {s === "train" ? "Training" : s === "val" ? "Validation" : "Test"} · {n}
                        </div>
                      );
                    })}
                  </div>
                  <div className="row mt-4" style={{ gap: 6 }}>
                    {splits.map((r) => (
                      <span key={r.slide_id} className="badge" style={{ borderColor: SPLIT_COLORS[r.split] }}>
                        <span className="dot" style={{ color: SPLIT_COLORS[r.split] }} />
                        <span className="mono">{r.slide_id}</span>
                      </span>
                    ))}
                  </div>
                  <div className="mt-4">
                    <Callout tone="info" title={<>Why split by slide? (<Term term="Data leakage">data leakage</Term>)</>}>
                      Neighbouring patches from one slide look alike. If some went to training and others to testing, the model would be tested on near-copies of what it memorised and the score would be inflated. Splitting whole slides prevents this; the rule is enforced in <span className="mono">wsipipe.data.split</span> and checked by <span className="mono">tests/test_split_leakage.py</span>. No patient identifiers are available, so slide is the grouping unit.
                    </Callout>
                  </div>
                </>
              )}
            </Card>
            <Card title="Get the data">
              <div className="prose">
                <p>
                  Official page: <a href="https://camelyon16.grand-challenge.org/Data/" target="_blank" rel="noreferrer noopener">camelyon16.grand-challenge.org</a>. The full set is roughly 700 GB; this project downloads a small subset with a resumable script that lists the selection first and refuses more than 2 GB unless you pass <code>--yes</code>:
                </p>
                <pre className="mono" style={{ background: "var(--bg-2)", border: "1px solid var(--border)", borderRadius: 8, padding: 12, overflowX: "auto", fontSize: 12.5 }}>python scripts/download_camelyon_subset.py --help</pre>
              </div>
            </Card>
          </>
        )}
        {tab === "openslide" && (
          <>
            <Callout tone="warning" title="Not a labelled test set">
              These public test images exist to exercise slide reading, tissue detection, tiling, QC, normalization and inference. They have no diagnostic labels and are distinct from CAMELYON16, so running the classifier on them does not measure its accuracy.
            </Callout>
            <Card title="Preprocessing survey" sub="Previously reported · results/survey_summary.csv">
              <DataTable<any>
                caption="OpenSlide sample slides"
                rows={survey}
                columns={[
                  { key: "slide", label: "Slide", render: (r) => <span className="mono">{r.slide}</span> },
                  { key: "vendor", label: "Vendor", render: (r) => r.vendor },
                  { key: "dims", label: "Dimensions", align: "right", render: (r) => `${fmtInt(r.width)} × ${fmtInt(r.height)}` },
                  { key: "levels", label: "Levels", align: "right", render: (r) => r.levels },
                  { key: "mpp", label: "µm/px", align: "right", render: (r) => fmtNum(r.mpp_x, 3) },
                  { key: "tissue", label: "Tissue", align: "right", render: (r) => fmtPct(r.tissue_fraction) },
                  { key: "qc", label: "QC pass", align: "right", render: (r) => fmtPct(r.qc_pass_rate) },
                ]}
              />
              <p className="faint mt-2" style={{ fontSize: 12 }}>
                Source: <a href="https://openslide.cs.cmu.edu/download/openslide-testdata/" target="_blank" rel="noreferrer noopener">openslide.cs.cmu.edu/download/openslide-testdata</a>. Only CMU-1-Small-Region (1.8 MB) is bundled; the others total ≈ 957 MB and are downloaded on request with <code>python scripts/download_samples.py</code>.
              </p>
            </Card>
          </>
        )}
        {tab === "synthetic" && (
          <Card title="Synthetic smoke-test dataset" action={<Badge tone="warning">Synthetic</Badge>}>
            <div className="prose">
              <p>
                360 artificially generated texture tiles from 12 synthetic "slides", produced by <code>scripts/make_synthetic_dataset.py</code> with a fixed seed. They are not microscopy and contain no patient data.
              </p>
              <ul>
                <li>Purpose: prove that training, checkpointing, evaluation, ONNX export, quantization and the C++ app run end to end on a CPU in about a minute.</li>
                <li>Its perfect scores (AUC 1.0) only show the synthetic task is trivial; they are not model performance.</li>
                <li>The synthetic model is listed as synthetic everywhere and is never used in place of the real CAMELYON16 model.</li>
                <li>Generated locally into <code>data/processed/synthetic_smoke/</code> (gitignored).</li>
              </ul>
            </div>
          </Card>
        )}
      </div>
    </>
  );
}
