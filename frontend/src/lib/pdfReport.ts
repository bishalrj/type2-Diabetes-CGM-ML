import jsPDF from "jspdf";
import autoTable from "jspdf-autotable";
import type {
  CGMHistoryResponse,
  LocalLIMEResponse,
  LocalSHAPResponse,
  PredictionHistoryItem,
} from "@/types/api";

export interface ReportBundle {
  prediction: PredictionHistoryItem;
  cgmHistory: CGMHistoryResponse | null;
  shap: LocalSHAPResponse;
  lime: LocalLIMEResponse;
}

export function generatePredictionPdfReport(bundle: ReportBundle): void {
  const { prediction, cgmHistory, shap, lime } = bundle;
  const doc = new jsPDF({ orientation: "portrait", unit: "mm", format: "a4" });
  const snap = prediction.feature_snapshot ?? {};

  // Header
  doc.setFillColor(15, 23, 42);
  doc.rect(0, 0, 210, 26, "F");
  doc.setTextColor(255, 255, 255);
  doc.setFontSize(14);
  doc.text("Explainable Type-2 Diabetes CGM Screening Report", 14, 12);
  doc.setFontSize(9);
  doc.text(
    `Prediction #${prediction.id}  |  Generated: ${new Date().toLocaleString()}`,
    14,
    19
  );

  doc.setTextColor(15, 23, 42);
  let y = 34;

  // Section 1: Subject & Model Summary
  doc.setFontSize(11);
  doc.text("1. Prediction & Model Metadata", 14, y);
  y += 3;

  autoTable(doc, {
    startY: y,
    head: [["Field", "Value"]],
    body: [
      ["Patient Identifier", `${prediction.patient_id}${prediction.is_simulated_input ? " (Simulated CGM Input)" : ""}`],
      ["Prediction Timestamp", new Date(prediction.predicted_at).toLocaleString()],
      ["Predicted Risk Category", prediction.risk_tier.toUpperCase()],
      ["Predicted Pattern Class", prediction.predicted_class],
      ["Raw Model Score", `${(prediction.risk_probability * 100).toFixed(2)}%`],
      ["Model Name / Version", `${shap.model_name} (${shap.model_version})`],
    ],
    theme: "grid",
    headStyles: { fillColor: [37, 99, 235] },
    styles: { fontSize: 9 },
  });

  y = (doc as unknown as { lastAutoTable: { finalY: number } }).lastAutoTable.finalY + 8;

  // Section 2: CGM Statistics
  doc.setFontSize(11);
  doc.text("2. Continuous Glucose Monitoring (CGM) Statistics", 14, y);
  y += 3;

  const meanGlu = cgmHistory?.metrics.mean_mg_dl ?? snap["mean_glucose"];
  const cvGlu = cgmHistory?.metrics.cv_percent ?? snap["cv_glucose"];
  const tir = cgmHistory?.metrics.time_in_range_70_180_pct ?? snap["tir_70_180_pct"];
  const tar = cgmHistory?.metrics.time_above_180_pct ?? snap["tar_above_180_pct"];
  const tbr = cgmHistory?.metrics.time_below_70_pct ?? snap["tbr_below_70_pct"];

  autoTable(doc, {
    startY: y,
    head: [["Metric", "Observed Value", "Metric", "Observed Value"]],
    body: [
      [
        "Mean Glucose",
        meanGlu !== null && meanGlu !== undefined ? `${meanGlu} mg/dL` : "Not available",
        "Glucose Variability (CV%)",
        cvGlu !== null && cvGlu !== undefined ? `${cvGlu}%` : "Not available",
      ],
      [
        "Time in Range (70–180)",
        tir !== null && tir !== undefined ? `${tir}%` : "Not available",
        "Time Above Range (>180)",
        tar !== null && tar !== undefined ? `${tar}%` : "Not available",
      ],
      [
        "Time Below Range (<70)",
        tbr !== null && tbr !== undefined ? `${tbr}%` : "Not available",
        "Total Valid Readings",
        String(cgmHistory?.total_readings ?? "Window snapshot"),
      ],
    ],
    theme: "grid",
    headStyles: { fillColor: [13, 148, 136] },
    styles: { fontSize: 9 },
  });

  y = (doc as unknown as { lastAutoTable: { finalY: number } }).lastAutoTable.finalY + 8;

  // Section 3: Clinical Inputs Provided
  doc.setFontSize(11);
  doc.text("3. Clinical Measurements Provided (Missing Values Not Fabricated)", 14, y);
  y += 3;

  const fmtVal = (key: string, unit = "") => {
    const val = snap[key];
    if (val === null || val === undefined) return "Not provided";
    return `${val}${unit}`;
  };
  const fmtBool = (key: string) => {
    const val = snap[key];
    if (val === null || val === undefined) return "Not provided";
    return val === 1 ? "Yes" : "No";
  };

  autoTable(doc, {
    startY: y,
    head: [["Clinical Parameter", "Value", "Clinical Parameter", "Value"]],
    body: [
      ["Age", fmtVal("age", " yrs"), "BMI", fmtVal("bmi", " kg/m²")],
      ["HbA1c", fmtVal("hba1c_percent", "%"), "Fasting Glucose", fmtVal("fasting_glucose_mg_dl", " mg/dL")],
      ["Systolic BP", fmtVal("systolic_bp", " mmHg"), "Diastolic BP", fmtVal("diastolic_bp", " mmHg")],
      ["Family Hx Diabetes", fmtBool("family_history_diabetes"), "Hypertension Hx", fmtBool("hypertension_history")],
    ],
    theme: "grid",
    headStyles: { fillColor: [71, 85, 105] },
    styles: { fontSize: 9 },
  });

  y = (doc as unknown as { lastAutoTable: { finalY: number } }).lastAutoTable.finalY + 8;

  // Section 4: SHAP Top Contributors
  doc.setFontSize(11);
  doc.text("4. SHAP Local Feature Contributions", 14, y);
  y += 3;

  autoTable(doc, {
    startY: y,
    head: [["Rank", "Feature", "Observed Value", "SHAP Value", "Direction"]],
    body: shap.all_feature_contributions.slice(0, 8).map((c) => [
      String(c.rank),
      c.feature,
      c.raw_value !== null && c.raw_value !== undefined ? String(c.raw_value) : "missing",
      c.shap_value.toFixed(4),
      c.direction.replace(/_/g, " "),
    ]),
    theme: "striped",
    headStyles: { fillColor: [37, 99, 235] },
    styles: { fontSize: 8.5 },
  });

  y = (doc as unknown as { lastAutoTable: { finalY: number } }).lastAutoTable.finalY + 8;

  // Section 5: LIME Local Rules
  if (y > 235) {
    doc.addPage();
    y = 20;
  }
  doc.setFontSize(11);
  doc.text(`5. LIME Local Surrogate Explanation (R² = ${lime.local_fidelity_r2.toFixed(3)})`, 14, y);
  y += 3;

  autoTable(doc, {
    startY: y,
    head: [["Rank", "LIME Rule", "Weight", "Direction"]],
    body: lime.most_influential_features.slice(0, 8).map((c) => [
      String(c.rank),
      c.rule,
      c.weight.toFixed(4),
      c.direction.replace(/_/g, " "),
    ]),
    theme: "striped",
    headStyles: { fillColor: [13, 148, 136] },
    styles: { fontSize: 8.5 },
  });

  y = (doc as unknown as { lastAutoTable: { finalY: number } }).lastAutoTable.finalY + 8;
  if (y > 255) {
    doc.addPage();
    y = 20;
  }

  // Disclaimer Box
  doc.setFontSize(8.5);
  doc.setTextColor(71, 85, 105);
  const disclaimer =
    "RESEARCH DISCLAIMER: This report is generated by an academic machine learning research prototype. " +
    "Model probabilities are uncalibrated cross-sectional scores and do not represent a medical diagnosis, " +
    "validated prospective diabetes onset risk, or treatment recommendation. SHAP/LIME attributions describe " +
    "mathematical model associations rather than causal mechanisms.";
  const splitText = doc.splitTextToSize(disclaimer, 182);
  doc.text(splitText, 14, y);

  doc.save(`t2d_cgm_report_prediction_${prediction.id}.pdf`);
}
