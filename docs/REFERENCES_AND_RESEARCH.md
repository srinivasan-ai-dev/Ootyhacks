# Scientific Literature & Open-Source Foundations

All algorithms and models integrated into **CANOPY-OS** are grounded in peer-reviewed research and verified public benchmarks:

1. **BioCLIP & Tree-of-Life Taxonomic Representation**
   - Stevens, S., Wu, J., Thompson, M. J., Campolongo, E. G., Song, C. H., Carlyn, D. E., Dong, L., Dahdul, W. M., Stewart, C., Berger-Wolf, T., Chao, W.-L., & Su, Y. (2024). *BioCLIP: A Vision Foundation Model for the Tree of Life*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2024). `arXiv:2311.18803` | DOI: `10.48550/arXiv.2311.18803`.
   - Gu, J., et al. (2025). *BioCLIP 2: Emergent Properties from Scaling Hierarchical Contrastive Learning*. `arXiv:2505.23883`.

2. **Acoustic Event Classification & Bioacoustic Embeddings (YAMNet, AudioSet, BirdNET, Perch)**
   - Gemmeke, J. F., Ellis, D. P. W., Freedman, D., Jansen, A., Lawrence, W., Moore, R. C., Plakal, M., & Ritter, M. (2017). *Audio Set: An ontology and human-labeled dataset for audio events*. IEEE ICASSP 2017. DOI: `10.1109/ICASSP.2017.7952261`.
   - Plakal, M., & Ellis, D. P. W. (Google Research). *YAMNet: MobileNet-v1 AudioSet Classifier & Embedding Extractor*.
   - Kahl, S., Wood, C. M., Eibl, M., & Klinck, H. (2021). *BirdNET: A deep learning solution for avian diversity monitoring*. Ecological Informatics, 61, 101236. DOI: `10.1016/j.ecoinf.2021.101236`.
   - Ghani, B., Denton, T., Kahl, S., & Klinck, H. (2023). *Global birdsong embeddings enable superior transfer learning for bioacoustic classification*. Scientific Reports, 13, 22876. DOI: `10.1038/s41598-023-49989-z`.

3. **Soundscape Ecology, PCEN & Bioacoustic Indices (NDSI, ACI)**
   - Wang, Y., Getreuer, P., Hughes, T., Lyon, R. F., & Saurous, R. A. (2017). *Trainable Frontend For Robust and Far-Field Keyword Spotting* (Per-Channel Energy Normalization — PCEN). IEEE ICASSP 2017.
   - Kasten, E. P., Gage, S. H., Fox, J., & Joo, W. (2012). *The Remote Environmental Assessment Laboratory's Acoustic Library: An Archive for Studying Soundscape Ecology* (NDSI). Ecological Informatics, 12, 50–67. DOI: `10.1016/j.ecoinf.2012.08.001`.
   - Pieretti, N., Farina, A., & Morri, D. (2011). *A new methodology to infer the singing activity of an avian community: The Acoustic Complexity Index (ACI)*. Ecological Indicators, 11, 868–873. DOI: `10.1016/j.ecolind.2010.11.005`.

4. **Open-Set Recognition, Split Conformal Prediction, Energy, NegLabel & Relative Mahalanobis**
   - Scheirer, W. J., Rocha, A., Sapkota, A., & Boult, T. E. (2013). *Toward Open Set Recognition*. IEEE TPAMI, 35(7), 1757–1772. DOI: `10.1109/TPAMI.2012.256`.
   - Liu, W., Wang, X., Owens, J., & Li, Y. (2020). *Energy-based Out-of-distribution Detection*. NeurIPS 2020.
   - Ren, J., Fort, S., Liu, J., Roy, A. G., Padhy, S., & Lakshminarayanan, B. (2021). *A Simple Fix to Mahalanobis Distance for Improving Near-OOD Detection* (Relative Mahalanobis Distance). `arXiv:2106.09022`.
   - Ming, Y., Cai, Z., Gu, J., Sun, Y., Li, W., & Li, Y. (2022). *Delving into Out-of-Distribution Detection with Vision-Language Representations* (MCM). NeurIPS 2022.
   - Jiang, X., Liu, F., Fang, Z., Chen, H., Liu, T., Zheng, F., & Han, B. (2024). *Negative Label Guided OOD Detection with Pretrained Vision-Language Models* (NegLabel). ICLR 2024.
   - Mortier, T., Bengs, V., Hüllermeier, E., Luca, S., & Waegeman, W. (2025). *Conformal Prediction in Hierarchical Classification* (CRSVP-r). AISTATS 2025, `arXiv:2501.19038`.
   - den Hengst, F., et al. (2025). *Hierarchical Conformal Classification*. NeurIPS 2025, `arXiv:2508.13288`.

5. **Camera-Trap Crop-Context Isolation, Geographical Priors & Fog Recovery**
   - Beery, S., Van Horn, G., & Perona, P. (2018). *Recognition in Terra Incognita*. ECCV 2018. `arXiv:1807.04975`.
   - Beery, S., Morris, D., & Yang, S. (2019). *Efficient Pipeline for Camera Trap Image Review* (MegaDetector). `arXiv:1907.06772`.
   - Mac Aodha, O., Cole, E., & Perona, P. (2019). *Presence-Only Geographical Priors for Fine-Grained Image Classification*. ICCV 2019.
   - Koh, P. W., et al. (2021). *WILDS: A Benchmark of in-the-Wild Distribution Shifts*. ICML 2021, `arXiv:2012.07421`.
   - Quitmeyer, A., et al. (2025). *Mothbox / Mothbot Autonomous Wildlife Monitoring*. `bioRxiv`.
   - He, K., Sun, J., & Tang, X. (2011). *Single Image Haze Removal Using Dark Channel Prior*. IEEE TPAMI, 33(12), 2341–2353. DOI: `10.1109/TPAMI.2010.168`.
   - Zuiderveld, K. J. (1994). *Contrast Limited Adaptive Histogram Equalization (CLAHE)*. Graphics Gems IV, pp. 474–485.

6. **Self-Supervised Contrastive Learning & Unsupervised Biological Discovery**
   - van den Oord, A., Li, Y., & Vinyals, O. (2018). *Representation Learning with Contrastive Predictive Coding (InfoNCE)*. `arXiv:1807.03748`.
   - Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). *A Simple Framework for Contrastive Learning of Visual Representations (SimCLR / NT-Xent)*. ICML 2020.
   - Campello, R. J. G. B., Moulavi, D., & Sander, J. (2013). *Density-Based Clustering Based on Hierarchical Density Estimates (HDBSCAN)*. PAKDD 2013.
   - McInnes, L., Healy, J., & Melville, J. (2018). *UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction*. `arXiv:1802.03426`.
   - Wolf, T., Thelen, S., & Beyerer, J. (2024). *Poison-Aware Open-Set Fungi Classification* (FungiCLEF 2024 Winner). CEUR-WS Vol-3740.
   - Etheredge, J. (2025). *Few-Shot Fungi Classification with Prototypical Networks* (FungiCLEF 2025 Winner). CEUR-WS.

