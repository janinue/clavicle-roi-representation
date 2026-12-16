# Additional figures for the evaluation of regression and classification models

We evaluated six ROI versions for both regression and classification on three architectures. Here, additional figures on prediction performance are given for more details.

## ROI versions:

no alignment: trilinear interpolation, nearest neighbor interpolation, inter-slice linear interpolation, no interpolation.
with alignment: trilinear interpolation, nearest neighbor interpolation.

## Architectures:

ResNet, ViT, MLP-Mixer; all adapted for 3D input images of 64x64x64 voxels.

## Figure Descriptions:

- *all_errors.png*: The figure shows error bars for all three architectures and all six ROI versions discussed in the paper for the regression task. The absolute prediction errors are shown in years.
- *CNN_reg.png*: The figure shows error bars for all six ROI versions with the ResNet regression models, stratified by age.
- *CNN_rel_cls.png*: The figure shows a barchart for ratios of misclassifications of all six ROI versions with the ResNet classification models, stratified by age.
- *VIT_reg.png*: The figure shows error bars for all six ROI versions with the ViT regression models, stratified by age.
- *VIT_rel_cls.png*: The figure shows a barchart for ratios of misclassifications of all six ROI versions with the ViT classification models, stratified by age.
- *MLP_reg.png*: The figure shows error bars for all six ROI versions with the MLP-Mixer regression models, stratified by age.
- *MLP_rel_cls.png*: The figure shows a barchart for ratios of misclassifications of all six ROI versions with the MLP-Mixer classification models, stratified by age.