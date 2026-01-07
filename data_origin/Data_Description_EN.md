# Data Description

**语言版本 / Language / 言語:** [中文](数据说明.md) | [English](Data_Description_EN.md) | [日本語](Data_Description_JP.md)

## Dataset Overview

This dataset contains annotated medical data for Named Entity Recognition (NER) tasks.

## Entity Labels

The dataset includes the following entity types:

| Label | Description | Category |
|-------|-------------|----------|
| **O** | Non-entity | Outside any named entity |
| **TREATMENT** | Treatment Method | Medical interventions, therapies, medications |
| **BODY** | Body Part | Anatomical locations, organs, body regions |
| **SIGN** | Disease Symptom | Clinical signs, symptoms, manifestations |
| **CHECK** | Medical Examination | Diagnostic tests, medical examinations |
| **DISEASE** | Disease Entity | Diseases, conditions, disorders |

## Annotation Format

The data follows the BIO (Beginning-Inside-Outside) tagging scheme:
- **B-[ENTITY]**: Beginning of an entity
- **I-[ENTITY]**: Inside an entity (continuation)
- **O**: Outside any entity

## Example

```
患    O
者    O
出    O
现    O
头    B-SIGN
痛    I-SIGN
,     O
需    O
要    O
进    O
行    O
C     B-CHECK
T     I-CHECK
检    I-CHECK
查    I-CHECK
```

## Usage

This annotated dataset is used for training BiLSTM, BiLSTM-CRF, and BiLSTM-CRF-BERT models for medical entity recognition tasks.
