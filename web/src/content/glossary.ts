// Two-level explanations used by tooltips and the Learn page.
export interface Term {
  simple: string;
  technical: string;
}

export const GLOSSARY: Record<string, Term> = {
  WSI: {
    simple: "A whole slide image: a microscope slide scanned into one enormous digital picture.",
    technical:
      "A multi-resolution (pyramidal) image, typically 10^9–10^10 pixels at level 0, stored in vendor formats (SVS, NDPI, TIFF) and read region-by-region through OpenSlide.",
  },
  Histopathology: {
    simple: "The study of thin, stained slices of tissue under a microscope.",
    technical:
      "Microscopic examination of fixed, sectioned and H&E-stained tissue; haematoxylin stains nuclei blue-purple, eosin stains cytoplasm and stroma pink.",
  },
  "Tissue mask": {
    simple: "A black-and-white map showing where the tissue is and where the empty glass is.",
    technical:
      "Binary mask from Otsu thresholding of the HSV saturation channel on a ≤1024 px thumbnail, followed by closing/opening, hole filling and small-object removal.",
  },
  Patch: {
    simple: "A small square piece cut from the big slide image so a computer can look at it.",
    technical:
      "A 256×256 px region at the target resolution (0.5 µm/px ≈ 20×), stored as level-0 coordinates and read lazily from the pyramid.",
  },
  Magnification: {
    simple: "How much the image is enlarged. 20× shows finer detail than 5×.",
    technical:
      "Nominal objective power; the pipeline works in microns per pixel instead, because the same objective can produce different pixel sizes on different scanners.",
  },
  "Microns per pixel": {
    simple: "How wide one pixel is in real life, measured in micrometres (thousandths of a millimetre).",
    technical:
      "openslide.mpp-x/y metadata. 0.25 µm/px ≈ 40×, 0.5 µm/px ≈ 20×. Used to pick the pyramid level and resampling factor for patches.",
  },
  "Quality control": {
    simple: "Automatic checks that throw away blurry, marked or faint pieces before the AI sees them.",
    technical:
      "Heuristic per-patch metrics (variance of Laplacian, Tenengrad, FFT high-frequency ratio, grey-level std, HSV ink/fold fractions) compared with fixed thresholds. Not validated against hand labels.",
  },
  "Stain normalization": {
    simple: "Adjusting colours so slides from different labs look more alike.",
    technical:
      "Reinhard: match LAB channel mean/std to a reference. Macenko: estimate H&E stain vectors by SVD in optical-density space and rescale stain concentrations to the reference.",
  },
  ResNet: {
    simple: "A well-known type of image-recognition AI made of many stacked layers.",
    technical:
      "Residual convolutional network; ResNet18 (11.7M parameters) with ImageNet initialisation and a 2-class head was trained here. ResNet50 is supported by the code but was not trained.",
  },
  Inference: {
    simple: "Using a trained AI model to make a prediction on new images.",
    technical:
      "Forward pass of the exported ONNX graph on preprocessed patches (RGB, INTER_AREA resize to 224, ImageNet mean/std), softmax over 2 logits, averaged over 4 flip views (TTA).",
  },
  "Probability heatmap": {
    simple: "A colour map on top of the slide showing where the model gave higher scores.",
    technical:
      "Patch-resolution raster of P(tumour) per scored patch. Not a segmentation; unscored and QC-rejected patches are drawn differently from low scores.",
  },
  "ROC-AUC": {
    simple: "How well the model separates the two classes across every possible cut-off. 0.5 is chance, 1.0 is perfect.",
    technical:
      "Area under the receiver operating characteristic curve (TPR vs FPR), computed rank-based with tie correction on held-out patch probabilities.",
  },
  Precision: {
    simple: "Among patches predicted as tumour, how many had tumour labels.",
    technical: "TP / (TP + FP) at the chosen decision threshold.",
  },
  Recall: {
    simple: "Among patches labelled as tumour, how many were identified by the model.",
    technical: "TP / (TP + FN) at the chosen decision threshold (sensitivity).",
  },
  Accuracy: {
    simple: "How often the model's predictions matched the available labels.",
    technical:
      "(TP + TN) / N. Misleading under class imbalance: only ~6% of held-out patches are tumour, so always predicting 'normal' would already score ~94%.",
  },
  "F1 score": {
    simple: "A single score that balances precision and recall.",
    technical: "Harmonic mean 2PR/(P+R) at the decision threshold selected on the validation slides.",
  },
  Quantization: {
    simple: "Shrinking a model by storing its numbers with less precision so it runs faster.",
    technical:
      "Static QDQ INT8 quantization (per-channel weights, QUInt8 activations) with ONNX Runtime, calibrated on real slide patches.",
  },
  ONNX: {
    simple: "A standard file format that lets the same AI model run in many programs and languages.",
    technical:
      "Open Neural Network Exchange graph (opset 17) exported from PyTorch with a dynamic batch axis; executed by ONNX Runtime from Python and C++.",
  },
  FP32: {
    simple: "Full-precision numbers (32 bits each) — the model's original form.",
    technical: "IEEE-754 single precision weights and activations.",
  },
  INT8: {
    simple: "Compact 8-bit numbers: smaller and often faster, with a small accuracy risk.",
    technical: "8-bit integer weights/activations with per-tensor/per-channel scale and zero-point.",
  },
  "Data leakage": {
    simple: "When information from the test images sneaks into training, making results look better than they are.",
    technical:
      "Here prevented by splitting at slide level: all patches of a slide belong to exactly one of train/validation/test (asserted in code and tests).",
  },
  TTA: {
    simple: "Test-time augmentation: the model looks at flipped copies of each patch and averages its answers.",
    technical: "Mean softmax over identity, horizontal, vertical and both flips (4 views), as in the reported evaluation.",
  },
};
