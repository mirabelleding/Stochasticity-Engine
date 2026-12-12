# Kafkaesque Stochasticity

This study examines the stochastic behaviour of Kafkaesque occurrences amidst the intricacies of existential absurdity, exploring temporal patterns, event dependence, latent states, and probabilistic forecasting through competing stochastic process models.

> *і смішно, і грішно.*

*For further [retrospections](https://github.com/mirabelleding/418teapot#pot_monologue).*

## Data Structures

### Occurrences

```json
{
    "occurred_at": "2026-11-04 14:00:00",
    "environment": "Others",
    "modality": "Message",
    "subject": "annoyance_1",
    "ka_score": 9,
    "testimony": "'Tis some remarkable happenstance of absurdity."
}
```

| Attribute | Description |
|---|---|
| `occurred_at` | Timestamp of the occurrence |
| `environment` | Environmental context |
| `modality` | Interaction modality |
| `subject` | Subject associated with the occurrence |
| `ka_score` | **Kafkaesque Absurdity Score**: <br>An integer from `1` to `10`, its string representation (`"1"`–`"10"`), or `"inf"`. <br> *Higher finite scores indicate greater perceived absurdity without implying proportional differences in magnitude. <br> `"inf"` denotes severity beyond the finite scale and should be assigned sparingly, reserved for exceptional occurrences.* |
| `testimony` | Description of the occurrence; distinguishes otherwise identical observations. Retained for descriptive and retrospective purposes, excluded from stochastic model estimation and forecasting. |

*Identical occurrences, including their testimonies, are not permitted.
Multiple occurrences with otherwise identical attributes may be recorded
provided their testimonies differ.*

#### Kafkaesque Absurdity Score - Scoring Guidelines

| Score | Severity | Description |
|---|---|---|
| 1–3 | Mild | Minor irrationality, logical inconsistency or bureaucratic inefficiency with limited practical consequences. |
| 4–6 | Moderate | Evidently unreasonable or counterproductive behaviour that obstructs productivity, rational decision-making or the stated objective. |
| 7–9 | Severe | Fundamental contradictions, substantial disregard for established facts, logical reasoning or practical constraints, with significant actual or potential consequences. |
| 10 | Extreme | Exceptional absurdity involving profound contradictions, an inversion of the stated objective or a fundamental disregard for rational, ethical or operational principles. |
| ∞ | Transcendent | Absurdity beyond the meaningful limits of the finite scoring framework, for which conventional severity comparisons become inadequate. |

### Subject Presence
Presence intervals are subject-specific, with support for multiple
non-overlapping intervals and ongoing presence.

When provided, these intervals define the subject's exposure, preventing
periods of non-presence from being misinterpreted as reduced occurrence
intensity.

```json
{
    "subject": "annoyance_1",
    "start": "2026-01-01 00:00:00",
    "end": "2026-07-01 23:59:59"
}
```
| Attribute | Description |
|---|---|
| `subject` | Subject identifier |
| `start` | Beginning of the presence interval |
| `end` | End of the presence interval (inclusive); `null` denotes ongoing presence |


### Changepoints

Changepoints represent identified temporal boundaries at which the underlying occurrence dynamics may have undergone structural changes.

```json
{
    "timestamp": "2026-11-01 00:00:00",
    "testimony": "some briliant testament to the boundless biodiversity of humanity."
}
```

| Attribute | Description |
|---|---|
| `timestamp` | Temporal location of the changepoint |
| `testimony` | Optional description of the circumstances motivating its identification |

Recorded changepoints represent candidate structural transitions rather than statistically established changes in the underlying process.

## Data Storage

Observations are maintained within the `kafkaesque` schema of the project's
multi-study PostgreSQL database. See the [Supabase documentation](../../supabase/)
for the database architecture and access control mechanisms.

*The modelling library remains independent of Supabase and PostgreSQL,
accepting observations regardless of their original data source.*