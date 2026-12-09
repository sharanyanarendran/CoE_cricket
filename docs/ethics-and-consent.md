# CricLens Ethics, Safety & Player Consent Policy

**Application**: CricLens  
**Guiding Principle**: Technical batting coaching assistance only; transparent and ethical handling of biometric data.

---

## 1. Non-Medical, Coaching-Only Disclaimer

1. **Coaching Assistance Only**:
   - CricLens is strictly a sports biomechanics coaching and performance analysis aid.
   - CricLens **NEVER** issues medical diagnoses, injury risk evaluations, or clinical advice.
   - Text generators and feedback templates are audited to prevent terminology implying pathology, strain warnings, or injury susceptibility (e.g. phrases such as "risk of knee tear", "spinal injury risk" are forbidden).
2. **Coach-in-the-Loop**:
   - Automated insights are designed to support, not replace, certified cricket coaches and physical conditioning trainers.

---

## 2. Minor Protection & Youth Athlete Consent

A significant proportion of cricket trainees are under 18 years of age.
- **Parental/Guardian Consent**: Explicit opt-in from parents or legal guardians is required before capturing or processing footage of athletes under 18.
- **Academy Agreements**: Partner academies must secure written consent forms stating that recordings are used solely for stroke analysis and algorithm fine-tuning.
- **Facial Redaction**: The debug overlay and stored pose sequences strip high-resolution raw facial textures; only 2D/3D skeleton keypoint coordinates are retained downstream.

---

## 3. Data Privacy & Storage (GDPR / DPDP Compliance)

1. **Transient Raw Video Processing**:
   - Raw video uploaded for analysis is processed in-memory or in short-lived scratch disks and deleted once pose sequence extraction is complete, unless explicitly opted in for dataset improvement.
2. **Biometric Anonymization**:
   - Downstream models (`packages/assessment`) train exclusively on canonicalized, normalized joint coordinates (`CanonicalSequence`), completely dissociated from player personal identifying information (PII).
3. **Right to Erasure**:
   - Players and parents can request immediate deletion of their clip sequences and assessment records via unique player UUIDs.
