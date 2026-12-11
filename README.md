# 🌿 Ecosystem AI Assistant

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)
![CRBDS](https://img.shields.io/badge/CRBDS-2026-green)

## 📖 Project Description

Ecosystem AI Assistant is an educational AI chatbot designed to make scientific knowledge about biodiversity, ecology, and natural ecosystems more accessible.

The project focuses initially on Costa Rica, leveraging existing scientific literature, environmental reports, and open biodiversity datasets to provide understandable and scientifically grounded answers.

The prototype combines:

- Retrieval-Augmented Generation (RAG).
- Parameter-efficient fine-tuning using LoRA.
- Qwen3-0.6B as the base language model.
- Scientific literature and biodiversity datasets.
- An interactive ecosystem question-answering chatbot.
- Comparative model evaluation and documentation.

The project is being developed as part of the **Costa Rica Big Data School 2026 (CRBDS 2026) Hackathon**.

## ❓ Research Question

> What's going on in this ecosystem?

From a technical and experimental perspective:

**Can a small language model fine-tuned on ecological conversations and augmented with scientific information improve the accuracy, relevance, and clarity of ecosystem-related answers compared to an unmodified language model?**

## 🎯 Objectives

### General Objective

Develop a lightweight AI-powered assistant capable of answering questions about ecosystems, biodiversity, and environmental processes using reliable scientific information.

### Specific Objectives

- Collect scientific literature and open ecological datasets.
- Build a conversational dataset for supervised fine-tuning.
- Evaluate the original Qwen3-0.6B model.
- Fine-tune the model using parameter-efficient techniques.
- Implement a RAG pipeline for scientific knowledge retrieval.
- Compare the original and fine-tuned models.
- Develop an interactive chatbot prototype.
- Publish the trained model on Hugging Face.

## 👥 Target Audience

- Biologists.
- Environmental engineers.
- Researchers.
- Students and educators.
- Tourists.
- Nature enthusiasts.
- People interested in environmental conservation.

## 🌎 Knowledge Domains

The assistant aims to cover the following topics:

| Domain | Description |
|---|---|
| Flora and fauna | Species, biodiversity, taxonomy, and ecological roles |
| Ecology | Ecosystem interactions, food webs, and ecological processes |
| Geology | Geological characteristics and their relationship with ecosystems |
| Climate | Climate patterns and environmental changes |
| Conservation | Endangered species, protected areas, and habitat preservation |
| Historical events | Documented environmental and ecological changes |
| Forest ecosystems | Tropical, dry, rain, and cloud forests |
| Marine ecosystems | Mangroves, coral reefs, and marine biodiversity |
| Ecological restoration | Habitat recovery and reforestation |
| Ecosystem services | Pollination, carbon storage, and water regulation |

## 🖼️ Project Pitch

The original project proposal, **Ecosystem Sandbox**

<img width="1082" height="607" alt="image" src="https://github.com/user-attachments/assets/f0ce4dcd-5e31-4fc6-a4f4-dfe0f8ed6435" />


## 🏗️ System Architecture

The proposed system consists of two complementary pipelines: scientific knowledge retrieval and language model fine-tuning.

### Knowledge Retrieval Pipeline

```mermaid
flowchart TD
    A[Scientific Papers] --> D[Data Collection]
    B[Environmental Reports] --> D
    C[Biodiversity Datasets] --> D
    D --> E[Text Extraction and Cleaning]
    E --> F[Document Chunking]
    F --> G[Multilingual Embeddings]
    G --> H[FAISS Vector Index]
    H --> I[Context Retrieval]
    I --> J[Qwen3-0.6B]
    J --> K[Educational Chatbot]
```

### Model Fine-Tuning Pipeline

```mermaid
flowchart LR
    A[Scientific Sources] --> B[Training Conversations]
    B --> C[Dataset Validation]
    C --> D[Qwen3-0.6B]
    D --> E[LoRA Fine-Tuning]
    E --> F[Fine-Tuned Model]
    F --> G[Hugging Face Hub]
```

Fine-tuning is intended to improve the educational behavior of the model, while RAG provides external scientific knowledge and source traceability.

## 📚 Data Sources

The following scientific and institutional repositories have been identified as candidate sources.

| Source | Information | URL |
|---|---|---|
| GBIF | Species occurrence records | https://www.gbif.org/ |
| BiodataCR | Costa Rican biodiversity | https://biodiversidad.go.cr/ |
| OpenAlex | Scientific publications | https://openalex.org/ |
| Dryad | Ecological research datasets | https://datadryad.org/ |
| SINAC | Conservation and protected areas | https://www.sinac.go.cr/ |
| Revista de Biología Tropical | Scientific research | https://revistas.ucr.ac.cr/ |
| SciELO Costa Rica | Open scientific literature | https://www.scielo.sa.cr/ |
| OBIS | Marine biodiversity | https://obis.org/ |
| UNA Repository | Academic research | https://repositorio.una.ac.cr/ |
| Kérwá | University of Costa Rica research | https://kerwa.ucr.ac.cr/ |

Only relevant content with compatible usage permissions will be incorporated into the project.

The documents actually indexed, with their licenses and metadata, are listed in `docs/Referencias.md` and audited in `data/processed/rag/corpus_audit.csv`.

## 📊 Dataset

The project uses two separate types of datasets.

### Fine-Tuning Dataset

A conversational dataset designed to improve the model's ability to explain ecological and environmental concepts.

The training examples will include:

- Scientific definitions.
- Questions about flora and fauna.
- Ecosystem descriptions.
- Ecological interactions.
- Conservation questions.
- Climate-related questions.
- Educational explanations.
- Context-based question answering.
- Uncertainty recognition.

**Target dataset size:** 300–600 validated conversational examples, subject to available time and computational resources.

### RAG Knowledge Base

A collection of scientific documents and structured biodiversity information, including:

- Research papers.
- Environmental reports.
- Species records.
- Ecological datasets.
- Research summaries.
- Scientific documentation.

**Initial target:** 15–40 scientific documents.


## 🤖 Base Model

| Property | Description |
|---|---|
| Model | Qwen3-0.6B |
| Developer | Qwen |
| Parameters | Approximately 0.6 billion |
| Architecture | Causal Language Model |
| Framework | Hugging Face Transformers |
| Fine-tuning method | LoRA |
| Model repository | https://huggingface.co/Qwen/Qwen3-0.6B |

The model was selected because of its relatively small parameter count and suitability for resource-constrained experimentation.

## ⚙️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| JupyterLab | Development environment |
| PyTorch | Machine learning framework |
| Transformers | Model loading and inference |
| PEFT | Parameter-efficient fine-tuning |
| TRL | Supervised fine-tuning |
| Hugging Face Datasets | Dataset management |
| Sentence Transformers | Document embeddings |
| FAISS | Vector similarity search |
| PyMuPDF | Scientific PDF extraction |
| Trafilatura | Web content extraction |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Evaluation and fallback retrieval |
| Streamlit | Interactive chatbot interface |
| GitHub | Version control and documentation |
| Hugging Face Hub | Model distribution |

## 💻 Computational Resources

The project is designed around the computational constraints of the CRBDS 2026 Hackathon.




## 📅 Project Plan

The project follows a 10-hour development schedule.

| Time | Activity | Deliverable |
|---|---|---|
| Hour 1 | Project planning, repository setup, and initial research | GitHub repository and README |
| Hour 2 | Scientific data collection and dataset preparation | Initial knowledge corpus |
| Hour 3 | Dataset validation and base model testing | Training dataset and baseline results |
| Hour 4 | LoRA fine-tuning | Training checkpoints |
| Hour 5 | RAG implementation and model integration | Retrieval pipeline |
| Hour 6 | Chatbot development | Functional prototype |
| Hour 7 | Comparative model evaluation | Experimental results |
| Hour 8 | Hugging Face publication and presentation development | Published model |
| Hour 9 | Repository updates and final documentation | Complete repository |
| Hour 10 | Demo recording, presentation practice, and final submission | Hackathon deliverables |



## 🤗 Hugging Face Model

The LoRA adapter is published on Hugging Face.

**Adapter URL:** [GramatikL/qwen3-0.6b-cr-eco-lora](https://huggingface.co/GramatikL/qwen3-0.6b-cr-eco-lora). The files are in the `qwen3-0.6b-cr-eco-lora/` subfolder of the repo, so load it with `subfolder="qwen3-0.6b-cr-eco-lora"`.

**Base model:** [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)

## ▶️ Running the Chatbot

```bash
pip install -r requirements.txt
cp .env.example .env        # sets ADAPTER_PATH; without it the base model runs
streamlit run app/streamlit_app.py
```

Run the command from the repository root. The app opens at http://localhost:8501. The sidebar lets you turn RAG on and off and set the number of fragments and the minimum similarity (default 0.82, from `RAG_MIN_SCORE`).

To change which documents are indexed, edit `src/rag/corpus.json` and rebuild the index with `python -m src.rag.build_index`. See `docs/RAG_Methodology.md`.

## 👨‍💻 Team Members

| Member | University | Roles | Contact |
|---|---|---|---|
| ![Jurgen Herrera](docs/team/jurgen.jpg) | Universidad Nacional de Costa Rica (UNA) | Data Engineering, AI Development, Fine-Tuning, RAG, Evaluation | LinkedIn / Email — TBD |

**Developer:** Jurgen Herrera Alfaro.

**Academic background:** Information Systems Engineering.

**Original project proposal:** Diego Obando — Ecosystem Sandbox.

## ⚠️ Limitations

- Limited computational resources and development time.
- Restricted model capacity compared to larger language models.
- Dependence on the quality and coverage of scientific sources.
- Potential hallucinations and incorrect scientific interpretations.
- Limited geographic and taxonomic coverage during the prototype stage.

The assistant is intended as an educational tool and should not replace expert scientific assessments.

## 🔮 Future Work

- Expand the scientific knowledge base.
- Incorporate additional ecosystems and geographic regions.
- Support multilingual conversations.
- Integrate real-time biodiversity databases.
- Implement geospatial analysis and interactive maps.
- Include species identification through images.
- Improve scientific citation accuracy.
- Develop more advanced ecological reasoning capabilities.



## 🙏 Acknowledgments

- Costa Rica Big Data School 2026.
- Centro Nacional de Alta Tecnología (CeNAT).
- Centro Nacional de Computación Avanzada (CNCA).
- Universidad Nacional de Costa Rica (UNA).
- Open scientific data providers and research institutions.
- Qwen and the Hugging Face open-source community.

---

Developed for the **CRBDS 2026 Hackathon**.

*Making ecosystem knowledge accessible through artificial intelligence.*
