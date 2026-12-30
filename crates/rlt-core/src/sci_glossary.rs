//! Opt-in MIT-licensed scientific and academic glossary for EN, DE, and ES.
//!
//! Intended for [`crate::Checker::with_ignored_words`] when checking scientific papers, theses,
//! and technical reports so domain terms, SI/physics units, and standard abbreviations are not
//! flagged as spelling errors. Kept opt-in so default LanguageTool-parity benchmarks stay
//! unchanged.

/// Common SI/physics/CS units and scholarly abbreviations shared across EN, DE, and ES.
const COMMON: &[&str] = &[
    // Reference & scholarly abbreviations
    "eq", "Eq", "Eqs", "DOI", "ISBN", "ISSN", "arXiv", "Scopus", "BibTeX", "LaTeX",
    // Energy, astronomy, length, time, electrical, radio units
    "eV", "meV", "keV", "MeV", "GeV", "TeV", "PeV",
    "mV", "kV", "MV", "mK", "nK", "dBm", "dBi",
    "kpc", "Mpc", "Gpc", "nm", "mm", "cm", "km",
    "ns", "ms", "ps", "fs", "kHz", "MHz", "GHz", "THz",
    "kB", "MB", "GB", "TB", "rms", "FWHM", "SNR",
    // Math, stats & ML acronyms
    "ODE", "ODEs", "PDE", "PDEs", "PDF", "PDFs",
    "CPU", "CPUs", "GPU", "GPUs", "API", "APIs",
    "LLM", "LLMs", "CNN", "CNNs", "RNN", "RNNs", "LSTM", "LSTMs",
    "RMSE", "MAE", "AUC", "ROC", "SVD", "PCA", "FFT", "SGD", "MCMC", "ADMM",
    "QCD", "QED", "CMB",
];

/// English scientific and academic terms not present in general-purpose spelling dictionaries.
const EN: &[&str] = &[
    "qubit", "qubits", "instanton", "instantons", "soliton", "solitons",
    "fermionic", "bosonic", "electroweak", "quasiparticle", "quasiparticles",
    "wavenumber", "wavenumbers", "worldline", "worldlines", "worldsheet", "worldsheets",
    "depinning", "detuning", "beamformed", "beamforming",
    "subsquare", "subsquares", "polytomy", "polytomies",
    "eigenstate", "eigenstates", "eigenmode", "eigenmodes",
    "eigenfunction", "eigenfunctions", "eigenspace", "eigenspaces",
    "commutator", "commutators", "hamiltonian", "lagrangian", "hermitian", "unitary",
    "nonperturbative", "perturbative", "renormalizable", "renormalization",
    "nonparametric", "subspace", "subspaces", "superposition", "decoherence",
    "hadronic", "baryonic", "leptonic", "neutrino", "neutrinos",
    "boson", "bosons", "fermion", "fermions", "phonon", "phonons",
    "magnon", "magnons", "exciton", "excitons", "polariton", "polaritons",
    "skyrmion", "skyrmions", "anyon", "anyons",
    "hyperparameter", "hyperparameters", "backpropagation", "autoencoder", "autoencoders",
    "regularizer", "regularization", "collinearity",
    "heteroscedasticity", "homoscedasticity", "covariate", "covariates",
    "confounder", "confounders", "ablations", "preprint", "preprints",
    "dataset", "datasets", "metadata", "middleware", "toolchain",
    "subsampling", "downsampling", "upsampling", "oversampling", "undersampling",
    "Wasserstein", "Lyapunov", "Polyakov", "Bayesian", "Markovian",
    "Gaussian", "Lorentzian", "Riemannian", "Frobenius", "Jacobian", "Hessian",
    "Kullback", "Leibler", "Chebyshev", "Dirichlet", "Laplacian",
    "Kruskal", "Wallis", "Wilcoxon", "Kolmogorov", "Smirnov",
    "Schrödinger", "Boltzmann", "Bernoulli",
];

/// German scientific and academic terms.
const DE: &[&str] = &[
    "Qubit", "Qubits", "Instanton", "Instantons", "Soliton", "Solitonen",
    "Eigenwert", "Eigenwerte", "Eigenvektor", "Eigenvektoren",
    "Eigenzustand", "Eigenzustände", "Hyperparameter", "Hyperparametern",
    "Datensatz", "Datensätze", "Datensätzen", "Metadaten",
    "Preprint", "Preprints", "Korollar", "Vektorraum", "Hilbertraum", "Banachraum",
    "Diskretisierung", "Regularisierung", "Normalisierung", "Tokenisierung",
    "Vektorisierung", "Parallelisierung", "Quantisierung", "Destillation",
    "Benchmark", "Benchmarks", "Regressionstest", "Regressionstests",
    "Konfidenzintervall", "Signifikanzniveau", "Korrelationskoeffizient",
    "Kovarianz", "Autoencoder", "Wasserstein", "Lyapunov", "Polyakov",
    "Laufzeitkomplexität", "Skalierbarkeit", "Schrödinger", "Boltzmann",
];

/// Spanish scientific and academic terms.
const ES: &[&str] = &[
    "qubit", "qubits", "cúbit", "cúbits", "instanton", "solitón", "solitones",
    "autovalor", "autovalores", "autovector", "autovectores",
    "hiperparámetro", "hiperparámetros", "metadatos", "preprint", "preprints",
    "fermiónico", "bosónico", "cuasipartícula", "cuasipartículas",
    "electrodébil", "renormalizable", "renormalización", "decoherencia",
    "bosón", "fermión", "fonón", "excitón", "skyrmión",
    "autoencoder", "retropropagación", "colinealidad",
    "heterocedasticidad", "homocedasticidad", "covariable", "covariables",
    "discretización", "regularización", "tokenización", "vectorización",
    "paralelización", "cuantización", "destilación", "escalabilidad",
    "Wasserstein", "Lyapunov", "Polyakov", "Schrödinger", "Boltzmann",
];

/// Return the opt-in MIT scientific glossary entries for `lang` (`"en"`, `"de"`, `"es"`, or any
/// language code to receive the shared SI/math/CS terms).
#[must_use]
pub fn scientific_glossary(lang: &str) -> Vec<&'static str> {
    let base = lang.split(['-', '_']).next().unwrap_or(lang);
    let extra: &[&str] = match base {
        "en" => EN,
        "de" => DE,
        "es" => ES,
        _ => &[],
    };
    let mut out = Vec::with_capacity(COMMON.len() + extra.len());
    out.extend_from_slice(COMMON);
    out.extend_from_slice(extra);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glossary_returns_shared_and_language_specific_terms() {
        let en = scientific_glossary("en-US");
        assert!(en.contains(&"keV"));
        assert!(en.contains(&"Eq"));
        assert!(en.contains(&"qubit"));
        let de = scientific_glossary("de");
        assert!(de.contains(&"Mpc"));
        assert!(de.contains(&"Tokenisierung"));
        let es = scientific_glossary("es");
        assert!(es.contains(&"ODEs"));
        assert!(es.contains(&"cuantización"));
        // Common fallback for other languages.
        let fr = scientific_glossary("fr");
        assert!(fr.contains(&"arXiv"));
        assert!(!fr.contains(&"qubit"));
    }
}
