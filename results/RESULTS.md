# Results

All numbers are produced by the scripts in `scripts/`. CV rows: mean ± std over all folds of all repeats. LODO: pooled predictions.


## Fdataset - cv5

| Method         | AUC             | AUPR            |
|:---------------|:----------------|:----------------|
| MV-HGAT (ours) | 0.9392 ± 0.0072 | 0.4878 ± 0.0273 |
| MBiRW          | 0.8831 ± 0.0095 | 0.3105 ± 0.0187 |
| DRRS           | 0.8787 ± 0.0123 | 0.3893 ± 0.0174 |
| SCMFDD         | 0.8934 ± 0.0102 | 0.4946 ± 0.0199 |
| NIMCGCN        | 0.8384 ± 0.0089 | 0.0956 ± 0.0137 |
| LAGCN          | 0.8333 ± 0.0152 | 0.1328 ± 0.0181 |


## Fdataset - cv10

| Method         | AUC             | AUPR            |
|:---------------|:----------------|:----------------|
| MV-HGAT (ours) | 0.9511 ± 0.0083 | 0.5207 ± 0.0354 |
| MBiRW          | 0.8899 ± 0.0163 | 0.3301 ± 0.0283 |
| DRRS           | 0.8940 ± 0.0141 | 0.4012 ± 0.0288 |
| SCMFDD         | 0.9095 ± 0.0163 | 0.5476 ± 0.0262 |
| NIMCGCN        | 0.8433 ± 0.0146 | 0.1006 ± 0.0200 |
| LAGCN          | 0.8534 ± 0.0164 | 0.1771 ± 0.0236 |


## Fdataset - lodo

| Method         |    AUC |   AUPR |   mean per-disease AUC |   diseases |
|:---------------|-------:|-------:|-----------------------:|-----------:|
| MV-HGAT (ours) | 0.8187 | 0.1662 |                 0.8505 |        313 |
| MBiRW          | 0.7855 | 0.2143 |                 0.7944 |        313 |
| DRRS           | 0.6902 | 0.0732 |                 0.7398 |        313 |
| SCMFDD         | 0.7004 | 0.0673 |                 0.7439 |        313 |
| NIMCGCN        | 0.7398 | 0.0332 |                 0.7132 |        313 |
| LAGCN          | 0.7181 | 0.06   |                 0.6977 |        313 |


## Cdataset - cv5

| Method         | AUC             | AUPR            |
|:---------------|:----------------|:----------------|
| MV-HGAT (ours) | 0.9602 ± 0.0052 | 0.5862 ± 0.0260 |
| MBiRW          | 0.9108 ± 0.0064 | 0.4260 ± 0.0172 |
| DRRS           | 0.9069 ± 0.0096 | 0.5021 ± 0.0208 |
| SCMFDD         | 0.9125 ± 0.0080 | 0.5879 ± 0.0207 |
| NIMCGCN        | 0.8746 ± 0.0086 | 0.1174 ± 0.0150 |
| LAGCN          | 0.8649 ± 0.0094 | 0.2256 ± 0.0259 |


## Cdataset - cv10

| Method         | AUC             | AUPR            |
|:---------------|:----------------|:----------------|
| MV-HGAT (ours) | 0.9676 ± 0.0058 | 0.6166 ± 0.0324 |
| MBiRW          | 0.9149 ± 0.0109 | 0.4442 ± 0.0282 |
| DRRS           | 0.9168 ± 0.0137 | 0.5144 ± 0.0316 |
| SCMFDD         | 0.9248 ± 0.0139 | 0.6334 ± 0.0309 |
| NIMCGCN        | 0.8798 ± 0.0098 | 0.1183 ± 0.0160 |
| LAGCN          | 0.8756 ± 0.0129 | 0.2740 ± 0.0414 |


## Cdataset - lodo

| Method         |    AUC |   AUPR |   mean per-disease AUC |   diseases |
|:---------------|-------:|-------:|-----------------------:|-----------:|
| MV-HGAT (ours) | 0.8887 | 0.3172 |                 0.8848 |        409 |
| MBiRW          | 0.8317 | 0.3663 |                 0.8337 |        409 |
| DRRS           | 0.7291 | 0.1084 |                 0.7728 |        409 |
| SCMFDD         | 0.7606 | 0.0908 |                 0.7833 |        409 |
| NIMCGCN        | 0.8038 | 0.0733 |                 0.766  |        409 |
| LAGCN          | 0.754  | 0.1365 |                 0.7344 |        409 |


## Ablation - Fdataset (cv5)

| Variant                         | AUC             | AUPR            |
|:--------------------------------|:----------------|:----------------|
| Full MV-HGAT                    | 0.9392 ± 0.0072 | 0.4878 ± 0.0273 |
| w/o hidden-link supervision     | 0.9388 ± 0.0058 | 0.5472 ± 0.0176 |
| w/o cold-start practice         | 0.9410 ± 0.0059 | 0.4968 ± 0.0285 |
| w/o MONDO semantic view         | 0.9357 ± 0.0058 | 0.4957 ± 0.0269 |
| + drug-gene-disease bridge      | 0.9408 ± 0.0057 | 0.4896 ± 0.0270 |
| benchmark similarities only     | 0.9397 ± 0.0061 | 0.4825 ± 0.0180 |
| w/o gene views                  | 0.9438 ± 0.0058 | 0.4708 ± 0.0258 |
| w/o degree gate                 | 0.9391 ± 0.0075 | 0.4698 ± 0.0353 |
| w/o ECFP chemical view          | 0.9378 ± 0.0062 | 0.4670 ± 0.0302 |
| w/o view attention (plain mean) | 0.9381 ± 0.0078 | 0.4669 ± 0.0336 |
| w/o multi-view propagation head | 0.9304 ± 0.0091 | 0.4256 ± 0.0398 |


### Sensitivity - Fdataset - hidden

|   value |      AUC |     AUC_std |     AUPR |   AUPR_std |
|--------:|---------:|------------:|---------:|-----------:|
|      16 | 0.939225 | 0.000594106 | 0.474768 | 0.00661108 |
|      32 | 0.940631 | 0.00312755  | 0.47918  | 0.0181769  |
|      64 | 0.938883 | 0.00357833  | 0.520866 | 0.00753377 |
|     128 | 0.940499 | 0.00434166  | 0.465107 | 0.0166773  |

### Sensitivity - Fdataset - layers

|   value |      AUC |    AUC_std |     AUPR |   AUPR_std |
|--------:|---------:|-----------:|---------:|-----------:|
|       1 | 0.940311 | 0.00100325 | 0.52569  | 0.0254672  |
|       2 | 0.938883 | 0.00357833 | 0.520866 | 0.00753377 |
|       3 | 0.938097 | 0.00455422 | 0.479406 | 0.0152542  |

### Sensitivity - Fdataset - neg_ratio

|   value |      AUC |     AUC_std |     AUPR |   AUPR_std |
|--------:|---------:|------------:|---------:|-----------:|
|       1 | 0.941544 | 0.000619494 | 0.462948 | 0.0429495  |
|       2 | 0.938883 | 0.00357833  | 0.520866 | 0.00753377 |
|       5 | 0.939199 | 0.00482305  | 0.522974 | 0.0196374  |
|      10 | 0.941993 | 0.000647404 | 0.486899 | 0.0407967  |

### Sensitivity - Fdataset - k

|   value |      AUC |    AUC_std |     AUPR |   AUPR_std |
|--------:|---------:|-----------:|---------:|-----------:|
|       5 | 0.943273 | 0.00426714 | 0.521803 | 0.00841817 |
|      10 | 0.938883 | 0.00357833 | 0.520866 | 0.00753377 |
|      20 | 0.938057 | 0.00568816 | 0.506289 | 0.00681943 |
|      40 | 0.932302 | 0.00132242 | 0.474956 | 0.0262252  |

### Sensitivity - Fdataset - drop_edge

|   value |      AUC |    AUC_std |     AUPR |   AUPR_std |
|--------:|---------:|-----------:|---------:|-----------:|
|     0.1 | 0.943699 | 0.00220819 | 0.505237 | 0.00240555 |
|     0.2 | 0.938883 | 0.00357833 | 0.520866 | 0.00753377 |
|     0.4 | 0.942721 | 0.00448188 | 0.521795 | 0.0153146  |
|     0.6 | 0.934871 | 0.00321796 | 0.482928 | 0.0134852  |

### View attention - Fdataset - Drug nodes

| relation       |   mean_beta |
|:---------------|------------:|
| view:gene_r    |   0.0998854 |
| view:chem_ecfp |   0.1057    |
| view:chem_cdk  |   0.110263  |
| assoc>drug     |   0.684152  |

### View attention - Fdataset - Disease nodes

| relation       |   mean_beta |
|:---------------|------------:|
| view:gene_d    |    0.185826 |
| view:pheno_mim |    0.194703 |
| view:sem_mondo |    0.206813 |
| assoc>disease  |    0.412658 |

### View attention - Cdataset - Drug nodes

| relation       |   mean_beta |
|:---------------|------------:|
| view:chem_cdk  |   0.0755159 |
| view:gene_r    |   0.0783728 |
| view:chem_ecfp |   0.0792376 |
| assoc>drug     |   0.766874  |

### View attention - Cdataset - Disease nodes

| relation       |   mean_beta |
|:---------------|------------:|
| view:gene_d    |    0.171591 |
| view:sem_mondo |    0.172699 |
| view:pheno_mim |    0.204997 |
| assoc>disease  |    0.450713 |

## Cross-dataset: Fdataset -> Cdataset

57 new links among 174330 candidate pairs (random AUPR = 0.0003)

| Method         |    AUC |   AUPR |
|:---------------|-------:|-------:|
| MV-HGAT (ours) | 0.9435 | 0.0086 |
| MBiRW          | 0.8979 | 0.0136 |
| DRRS           | 0.9304 | 0.0090 |
| SCMFDD         | 0.8435 | 0.0098 |
| NIMCGCN        | 0.8312 | 0.0022 |
| LAGCN          | 0.8253 | 0.0017 |



# Case studies - Cdataset


## Alzheimer disease type 1 (OMIM 104300)

Known drugs (8): alpha-Tocopherol, Valproic Acid, Tacrine, (-)-Galantamine, Donepezil, Rivastigmine, Selegiline, Memantine

Disease view attention: assoc>disease 0.42, pheno_mim 0.21, sem_mondo 0.19

|   rank | drugbank_id   | drug               |   score | CTD_curated   | known_in_Fdataset   |   clinical_trials | top_evidence                          |
|-------:|:--------------|:-------------------|--------:|:--------------|:--------------------|------------------:|:--------------------------------------|
|      1 | DB00915       | Amantadine         |  0.9016 | -             | -                   |                49 | chem_ecfp (+0.179), chem_cdk (+0.147) |
|      2 | DB01219       | Dantrolene         |  0.7388 | -             | -                   |                 0 | gene_d (+0.225), pheno_mim (+0.207)   |
|      3 | DB00268       | Ropinirole         |  0.5113 | -             | -                   |                 0 | assoc (+0.311), gene_r (+0.171)       |
|      4 | DB00413       | Pramipexole        |  0.5075 | -             | -                   |                 1 | assoc (+0.323), sem_mondo (+0.120)    |
|      5 | DB01367       | Rasagiline         |  0.5057 | -             | -                   |                 2 | assoc (+0.225), chem_cdk (+0.165)     |
|      6 | DB00167       | L-Isoleucine       |  0.4822 | -             | -                   |                 0 | assoc (+0.205), pheno_mim (+0.175)    |
|      7 | DB01235       | Levodopa           |  0.4467 | -             | -                   |                 1 | assoc (+0.261), pheno_mim (+0.119)    |
|      8 | DB00392       | (+-)-Ethopropazine |  0.3784 | -             | -                   |                 0 | assoc (+0.297), pheno_mim (+0.101)    |
|      9 | DB00419       | Miglustat          |  0.3444 | -             | -                   |                 0 | pheno_mim (+0.295), gene_d (+0.128)   |
|     10 | DB00494       | Entacapone         |  0.3169 | therapeutic   | -                   |                 0 | assoc (+0.225), sem_mondo (+0.093)    |



## Malignant tumor of breast (OMIM 114480)

Known drugs (23): Goserelin, Pamidronic Acid, Conjugated estrogens, Megestrol Acetate, Gemcitabine, Epirubicin, Raloxifene, 5-Fluorouracil, Methotrexate, Vinblastine, Testosterone, Tamoxifen, Estradiol, Fulvestrant, Exemestane, Doxorubicin, Letrozole, Capecitabine, Fluoxymesterone, Anastrozole, Paclitaxel, Docetaxel, Lapatinib

Disease view attention: assoc>disease 0.46, pheno_mim 0.20, sem_mondo 0.17

|   rank | drugbank_id   | drug                        |   score | CTD_curated                  | known_in_Fdataset   |   clinical_trials | top_evidence                           |
|-------:|:--------------|:----------------------------|--------:|:-----------------------------|:--------------------|------------------:|:---------------------------------------|
|      1 | DB00655       | Estrone                     |  0.9937 | -                            | -                   |                 0 | chem_ecfp (+0.041), chem_cdk (+0.030)  |
|      2 | DB00603       | Medroxyprogesterone Acetate |  0.9851 | marker/mechanism|therapeutic | -                   |                 0 | chem_ecfp (+0.031), chem_cdk (+0.023)  |
|      3 | DB00399       | Zoledronic Acid             |  0.9841 | therapeutic                  | -                   |                12 | gene_r (+0.047), chem_cdk (+0.018)     |
|      4 | DB00773       | Etoposide                   |  0.983  | therapeutic                  | -                   |                 4 | chem_cdk (+0.081), gene_r (+0.050)     |
|      5 | DB00762       | Irinotecan                  |  0.9589 | -                            | -                   |                17 | gene_r (+0.248), pheno_mim (+0.050)    |
|      6 | DB00541       | (+)-Vincristine             |  0.9539 | -                            | -                   |                 0 | chem_ecfp (+0.081), pheno_mim (+0.079) |
|      7 | DB00958       | Carboplatin                 |  0.9465 | therapeutic                  | -                   |                50 | gene_r (+0.114), gene_d (+0.070)       |
|      8 | DB00717       | Norethindrone               |  0.9391 | -                            | -                   |                 0 | gene_r (+0.095), chem_cdk (+0.066)     |
|      9 | DB00977       | Ethinylestradiol            |  0.9349 | -                            | -                   |                 0 | chem_cdk (+0.128), chem_ecfp (+0.069)  |
|     10 | DB00694       | Daunorubicin                |  0.9338 | -                            | -                   |                34 | chem_cdk (+0.232), chem_ecfp (+0.204)  |



## Prostate cancer (OMIM 176807)

Known drugs (9): Goserelin, Conjugated estrogens, Flutamide, Estradiol, Capecitabine, Bicalutamide, Estramustine, Mitoxantrone, Docetaxel

Disease view attention: assoc>disease 0.46, pheno_mim 0.21, sem_mondo 0.17

|   rank | drugbank_id   | drug           |   score | CTD_curated                  | known_in_Fdataset   |   clinical_trials | top_evidence                           |
|-------:|:--------------|:---------------|--------:|:-----------------------------|:--------------------|------------------:|:---------------------------------------|
|      1 | DB00563       | Methotrexate   |  0.9934 | therapeutic                  | -                   |                 0 | pheno_mim (+0.085), gene_d (+0.060)    |
|      2 | DB00997       | Doxorubicin    |  0.9808 | therapeutic                  | -                   |                28 | gene_d (+0.161), pheno_mim (+0.074)    |
|      3 | DB00947       | Fulvestrant    |  0.9616 | -                            | -                   |                16 | chem_cdk (+0.114), chem_ecfp (+0.088)  |
|      4 | DB01229       | Paclitaxel     |  0.9516 | therapeutic                  | -                   |                55 | chem_ecfp (+0.129), pheno_mim (+0.083) |
|      5 | DB00655       | Estrone        |  0.9378 | marker/mechanism             | -                   |                 0 | chem_cdk (+0.187), chem_ecfp (+0.131)  |
|      6 | DB00544       | 5-Fluorouracil |  0.901  | therapeutic                  | -                   |                17 | gene_d (+0.278), pheno_mim (+0.234)    |
|      7 | DB00441       | Gemcitabine    |  0.8918 | therapeutic                  | -                   |                17 | gene_d (+0.154), pheno_mim (+0.130)    |
|      8 | DB00398       | Sorafenib      |  0.8865 | -                            | -                   |                15 | gene_d (+0.151), pheno_mim (+0.123)    |
|      9 | DB00445       | Epirubicin     |  0.832  | therapeutic                  | -                   |                 2 | pheno_mim (+0.166), gene_d (+0.142)    |
|     10 | DB00624       | Testosterone   |  0.8273 | marker/mechanism|therapeutic | -                   |               125 | pheno_mim (+0.199), gene_d (+0.181)    |




# Case studies - Fdataset


## Alzheimer disease type 1 (OMIM 104300)

Known drugs (7): alpha-Tocopherol, Valproic Acid, Tacrine, (-)-Galantamine, Donepezil, Rivastigmine, Memantine

Disease view attention: assoc>disease 0.42, sem_mondo 0.21, pheno_mim 0.19

|   rank | drugbank_id   | drug         |   score | CTD_curated      | known_in_Cdataset   |   clinical_trials | top_evidence                           |
|-------:|:--------------|:-------------|--------:|:-----------------|:--------------------|------------------:|:---------------------------------------|
|      1 | DB00915       | Amantadine   |  0.9408 | -                | -                   |                49 | chem_cdk (+0.108), chem_ecfp (+0.099)  |
|      2 | DB00190       | Carbidopa    |  0.7589 | -                | -                   |                 0 | pheno_mim (+0.222), sem_mondo (+0.084) |
|      3 | DB00413       | Pramipexole  |  0.7392 | -                | -                   |                 1 | pheno_mim (+0.215), sem_mondo (+0.086) |
|      4 | DB00268       | Ropinirole   |  0.7078 | -                | -                   |                 0 | pheno_mim (+0.217), sem_mondo (+0.087) |
|      5 | DB00245       | Benztropine  |  0.6873 | -                | -                   |                 0 | pheno_mim (+0.250), sem_mondo (+0.096) |
|      6 | DB00810       | Biperiden    |  0.6335 | -                | -                   |                 0 | pheno_mim (+0.139), sem_mondo (+0.077) |
|      7 | DB00387       | Procyclidine |  0.6135 | -                | -                   |                 0 | pheno_mim (+0.177), sem_mondo (+0.073) |
|      8 | DB01367       | Rasagiline   |  0.5788 | -                | -                   |                 2 | pheno_mim (+0.137), sem_mondo (+0.072) |
|      9 | DB00747       | Boro-Scopol  |  0.5734 | marker/mechanism | -                   |                 0 | pheno_mim (+0.267), gene_r (+0.215)    |
|     10 | DB00714       | Apomorphine  |  0.5444 | -                | -                   |                 0 | pheno_mim (+0.121), sem_mondo (+0.064) |



## Malignant tumor of breast (OMIM 114480)

Known drugs (23): Goserelin, Pamidronic Acid, Conjugated estrogens, Megestrol Acetate, Gemcitabine, Epirubicin, Raloxifene, 5-Fluorouracil, Methotrexate, Vinblastine, Testosterone, Tamoxifen, Estradiol, Fulvestrant, Exemestane, Doxorubicin, Letrozole, Capecitabine, Fluoxymesterone, Anastrozole, Paclitaxel, Docetaxel, Lapatinib

Disease view attention: assoc>disease 0.42, sem_mondo 0.20, pheno_mim 0.20

|   rank | drugbank_id   | drug                        |   score | CTD_curated                  | known_in_Cdataset   |   clinical_trials | top_evidence                           |
|-------:|:--------------|:----------------------------|--------:|:-----------------------------|:--------------------|------------------:|:---------------------------------------|
|      1 | DB00603       | Medroxyprogesterone Acetate |  0.9967 | marker/mechanism|therapeutic | -                   |                 0 | chem_ecfp (+0.008), chem_cdk (+0.007)  |
|      2 | DB00655       | Estrone                     |  0.9956 | -                            | -                   |                 0 | chem_ecfp (+0.031), chem_cdk (+0.020)  |
|      3 | DB00399       | Zoledronic Acid             |  0.9869 | therapeutic                  | -                   |                12 | gene_r (+0.038), pheno_mim (+0.017)    |
|      4 | DB00007       | Leuprolide                  |  0.984  | -                            | -                   |                 3 | pheno_mim (+0.046), chem_ecfp (+0.038) |
|      5 | DB00541       | (+)-Vincristine             |  0.9645 | -                            | -                   |                 0 | chem_ecfp (+0.103), pheno_mim (+0.100) |
|      6 | DB00717       | Norethindrone               |  0.9628 | -                            | -                   |                 0 | gene_r (+0.082), chem_cdk (+0.065)     |
|      7 | DB00169       | Vitamin D3                  |  0.9532 | -                            | -                   |                 1 | chem_cdk (+0.056), chem_ecfp (+0.053)  |
|      8 | DB00762       | Irinotecan                  |  0.9512 | -                            | -                   |                17 | gene_r (+0.275), pheno_mim (+0.062)    |
|      9 | DB01196       | Estramustine                |  0.9495 | -                            | -                   |                 0 | chem_ecfp (+0.188), pheno_mim (+0.085) |
|     10 | DB00977       | Ethinylestradiol            |  0.9477 | -                            | -                   |                 0 | chem_cdk (+0.148), chem_ecfp (+0.076)  |



## Prostate cancer (OMIM 176807)

Known drugs (10): Leuprolide, Goserelin, Conjugated estrogens, Flutamide, Estradiol, Capecitabine, Bicalutamide, Estramustine, Mitoxantrone, Docetaxel

Disease view attention: assoc>disease 0.42, sem_mondo 0.20, pheno_mim 0.19

|   rank | drugbank_id   | drug             |   score | CTD_curated                  | known_in_Cdataset   |   clinical_trials | top_evidence                           |
|-------:|:--------------|:-----------------|--------:|:-----------------------------|:--------------------|------------------:|:---------------------------------------|
|      1 | DB00947       | Fulvestrant      |  0.9849 | -                            | -                   |                16 | chem_cdk (+0.052), chem_ecfp (+0.044)  |
|      2 | DB00563       | Methotrexate     |  0.9705 | therapeutic                  | -                   |                 0 | pheno_mim (+0.341), gene_d (+0.160)    |
|      3 | DB01229       | Paclitaxel       |  0.9419 | therapeutic                  | -                   |                55 | chem_ecfp (+0.163), pheno_mim (+0.124) |
|      4 | DB00997       | Doxorubicin      |  0.9302 | therapeutic                  | -                   |                28 | gene_d (+0.312), pheno_mim (+0.216)    |
|      5 | DB00655       | Estrone          |  0.9276 | marker/mechanism             | -                   |                 0 | chem_cdk (+0.197), chem_ecfp (+0.150)  |
|      6 | DB00544       | 5-Fluorouracil   |  0.8996 | therapeutic                  | -                   |                17 | gene_d (+0.240), pheno_mim (+0.226)    |
|      7 | DB00445       | Epirubicin       |  0.8118 | therapeutic                  | -                   |                 2 | pheno_mim (+0.232), gene_d (+0.171)    |
|      8 | DB00624       | Testosterone     |  0.7971 | marker/mechanism|therapeutic | -                   |               125 | pheno_mim (+0.215), gene_d (+0.168)    |
|      9 | DB00441       | Gemcitabine      |  0.7778 | therapeutic                  | -                   |                17 | gene_d (+0.253), pheno_mim (+0.247)    |
|     10 | DB00977       | Ethinylestradiol |  0.7658 | -                            | -                   |                 0 | chem_cdk (+0.277), chem_ecfp (+0.205)  |

