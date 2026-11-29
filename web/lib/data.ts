import raw from "@/data/results.json";

/** Shape of web/data/results.json, written by `python -m src.report.export_web_data` (null = not computed yet). */
export interface SiteData {
  generated: string;
  dataset: Record<string, { images: number; patients: number; quality_ok: number; healthy_images: number; healthy_patients: number }> | null;
  splits: Record<string, { images: number; patients: number }> | null;
  age_model: { test_mae: number | null; test_r2: number | null; test_n: number | null; test_pearson_r: number | null; train_oof_mae: number | null; best_alpha: number | null; features: number | null } | null;
  bias: { r_before: number | null; r_after: number | null; gap_sd: number | null; normal_range: [number | null, number | null] } | null;
  groups: { group: string; n_images: number; n_patients: number; mean_gap: number | null; ci: (number | null)[]; adj_diff: number | null; adj_ci: (number | null)[]; adj_p_bh: number | null }[] | null;
  dm_years: { effect_per_10_years: number | null; ci_low: number | null; ci_high: number | null; p: number | null; n_images: number | null } | null;
  automorph: { batches_done: number; images_with_features: number; failed: number } | null;
  explain: {
    linear: { biomarker: string; coef: number | null; ci: (number | null)[]; p_bh: number }[];
    cv_r2?: number | null;
    xgb?: { cv_r2: number | null; linear_cv_r2: number | null; chosen: string; agreement_rho: number | null; shap: { feature: string; mean_abs: number | null }[] };
  } | null;
  regions?: { region: string; n_images: number; enrichment: number | null; high_gap: number | null; low_gap: number | null }[] | null;
  deletion: { n_images: number; auc_important_mean: number; auc_random_mean: number; pct_images_important_gt_random: number } | null;
}

export const siteData = raw as unknown as SiteData;
