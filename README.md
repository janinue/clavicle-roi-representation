# ROI Representation for Deep Learning in Forensic Age Assessment

Code for ROI extraction, interpolation, and alignment of the medial clavicular sternal end in CT images, accompanying the paper

> **Evaluating the Effect of ROI Representation for Deep Learning in Forensic Age Assessment**
> J. Uedemann, M. Gerasimova, T. Krähling, A. Liebsch, R. Schulz, C. Ottow, A. Karch, A. Schmeling, L. Linsen
> *VISAPP 2027*

The paper compares six ROI representations of the clavicular sternal end (with and without alignment, different interpolation methods) for deep learning-based age estimation. The alignment uses a PCA-based method that focuses on the sternal end. The `figures/` folder contains the additional figures for the ViT and MLP-Mixer models referenced in the paper.

## Installation

```bash
git clone https://github.com/janinue/clavicle-roi-representation.git
cd clavicle-roi-representation
pip install -r requirements.txt
```

## Usage

`example.ipynb` shows the complete pipeline for a single CT scan:

1. Load a CT image and its clavicle segmentations (NIfTI). Segmentations should be generated using TotalSegmentator.
2. Extract the clavicle surface and align it to the sternal end.
3. Extract the aligned ROI volumes.
4. Extract the ROI volumes for versions where alignment is not used.

The CT data used in the paper cannot be shared. To run the notebook, use your own CT scan in which the medial clavicle ends are visible and corresponding segmentations, and adjust the file paths.

The alignment uses precomputed baseline clavicle surfaces and PCA transformations stored in `alignment/data/`.

## Citation

If you use this code, please cite our paper:

```bibtex
@inproceedings{uedemann2027roi,
  title     = {Evaluating the Effect of {ROI} Representation for Deep Learning in Forensic Age Assessment},
  author    = {Uedemann, Janin and Gerasimova, Maria and Kr{\"a}hling, Tobias and Liebsch, Aaron and Schulz, Ronald and Ottow, Christian and Karch, Andr{\'e} and Schmeling, Andreas and Linsen, Lars},
  booktitle = {Proceedings of the International Conference on Computer Vision Theory and Applications (VISAPP)},
  year      = {2027}
}
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

## Acknowledgments

This work was funded by the Deutsche Forschungsgemeinschaft (DFG, German Research Foundation) – 532694958. Calculations were performed on the HPC cluster PALMA II of the University of Münster, subsidised by the DFG (INST 211/667-1).