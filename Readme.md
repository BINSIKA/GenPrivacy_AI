#GenPrivacy-AI
##Privacy-Aware Synthetic Data Generation Under Limited Training Data

##Overview
As data privacy regulations(such as the GDPR and the European Data Protection Board's 2026 anonymisation guidelines) become stricter, organizations increasingly rely on synthetic data to share information safely. However, generating high-fidelity synthetic data from **small datasets** often caused deep generative models to memorize training records,creaing severe privacy risks.

**GenAI_Privacy** is a reproducible research pipeline that  benchmarks lightweight generative models to find the optimal trade-off between machine leaning utility and empirical privacy risk when training data is scarce.

## Core Research Questions
1.How does reducing thr training dataset size(10% to 100%) affect  the statistical fidelity of synthetic tabular data?

2.At what data-scarcity threshold to deep generative models(CTGAN, TVAE) begin to underperform compared to statistical baselines(Gaussian copula)?
3.How does empirical privacy risk (measured via distance to closest Record) scale with model complexity under limited data conditions?

Methodology & Architecture

The project utilizes a stict **Train on synthetic, Test on Real(TSTR)** evaluation protocol to ensure fair comparison.

###Experimental pipeline

'''text
[Real data (UCI Adult)]
        |
        |-->[Data scarcity simulation:10%,25%,50%,75%,100%]
        |
        ▼
        [Generative models]--> Gaussian copula(statistical Baseline)
                |            -->TVAE(Variational Autoencoder)
                |              -->CTGAN(Conditional GAN)
                |
                ▼
    [synthetic datasets]
                |
                |
                |->[Fidelity Evaluation]-> KS-Complement, TV-complement
                |-> [ML utility Evaluation] --> Train Random Forest on Synthetic , Teston Real
                |
                |-> [Privacy Risk evaluation] -> Distance to closestr Record (DCR),New Row synthesis

Tech stack

Generative AI: SDV
Evaluation: SDMetrices
Data & ML: Pandas ,Numpy ,Scikit_learn,XGBoost
Visualization:Matplotlib, seaborn

Project structure
GenPrivacy-AI/
├── configs/          # YAML files for reproducible experiment parameters
├── data/             # Raw, processed, and synthetic data (gitignored)
├── notebooks/        # Exploratory data analysis and visualization
├── src/              # Modularized Python code (data, models, evaluation)
│   ├── data/         # Data loading and scarcity splitting
│   ├── models/       # Wrapper classes for Copula, TVAE, CTGAN
│   └── evaluation/   # Fidelity, utility, and privacy metric calculators
├── scripts/          # CLI entry points to reproduce the full pipeline
├── tests/            # Unit tests for data and evaluation logic
└── results/          # Generated metrics, tables, and figures (gitignored)

Getting started & Reproducibilty

1.clone and setup 
git clone https://github.com/Binsika/GenPrivacy-AI.git
cd GenPrivacy-AI

#Create and activate virtual environment

python -m venv venv
source venv/bin/activate
# on Windows:
venv\Scripts\activate

2.Install Dependencies

pip install -r requirements.txt

3.Run the expeiments

note:This section will updated as the experiments conclude

