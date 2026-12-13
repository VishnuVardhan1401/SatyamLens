
## Phase 2 — Implemented Data Architecture

### Text Preprocessing Pipeline

```mermaid
flowchart TD
    A[LIAR TSV Files] --> C[Dataset Loaders]
    B[FEVER JSONL Files] --> C
    C --> D[Text Cleaning]
    D --> E[Schema Validation]
    E --> F[Label Encoding]
    F --> G[Duplicate and Leakage Audit]
    G --> H[Exploratory Data Analysis]
    G --> I[Benchmark Export]
    G --> J[Training Preparation]
    J --> K[Filtered Training Data]
    J --> L[Quarantine Records]
    H --> M[EDA Charts and Reports]
    I --> N[Parquet Storage]
    K --> N
    L --> N
    N --> O[Final Split Validation]
```

### Video Preprocessing Pipeline

```mermaid
flowchart TD
    A[FaceForensics++ Samples] --> B[Video Discovery]
    B --> C[Dataset Identity Parsing]
    C --> D[Metadata and Checksum Collection]
    D --> E[Video Manifest]
    E --> F[Sequential Video Validation]
    F --> G[Uniform Frame Sampling]
    G --> H[Aspect Ratio Preserving Resize]
    H --> I[Sample Image Storage]
    I --> J[Frame Manifest]
    J --> K[Source Group Validation]
    K --> L[Sample Only Output]
```

### Automated Quality Assurance

```mermaid
flowchart LR
    A[Preprocessing Modules] --> B[Pytest]
    B --> C[Text Tests]
    B --> D[Training Preparation Tests]
    B --> E[Video Tests]
    C --> F[Test Reports]
    D --> F
    E --> F
```

### Implementation Status

| Component | Status |
|---|---|
| Text dataset loaders | Implemented |
| Text preprocessing | Implemented |
| Label encoding | Implemented |
| Duplicate auditing | Implemented |
| Exploratory data analysis | Implemented |
| Parquet export | Implemented |
| Video manifest | Implemented |
| Frame extraction | Implemented for samples |
| Exact split validation | Implemented |
| Automated testing | 72 tests passed |
| NLP classification models | Pending |
| Embedding models | Pending |
| Vector database integration | Pending |
| Evidence retrieval | Pending |
| Deepfake model training | Pending |
| Multimodal orchestration | Pending |
| Application API integration | Pending |
| Frontend application | Pending |

The implemented preprocessing layer provides
the data foundation for future model development.


## Phase 3 — NLP Classification Architecture

```mermaid
flowchart TD
    A[LIAR Processed Dataset] --> B[Data Validation]
    B --> C[Classical ML Pipeline]
    B --> D[RoBERTa Fine-Tuning]
    C --> E[Validation Model Comparison]
    D --> E
    E --> F[Frozen RoBERTa Model]
    F --> G[Held-Out Test Evaluation]
    F --> H[ClaimPredictor]
    H --> I[Unverified Prediction]
    I --> J[Future Evidence Verification]
```

### Components

- data.py: Dataset loading, normalization and validation
- metrics.py: Multiclass performance evaluation
- train_baselines.py: Classical model training and tuning
- train_transformer.py: RoBERTa fine-tuning
- evaluate.py: Model selection and held-out evaluation
- predict.py: Reusable claim inference