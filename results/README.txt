COMPLETED EXPERIMENT EVIDENCE

full/ contains the actual GPU study on 25,200 prepared leaf images.
All eleven fits completed, followed by evaluation of five fixed finalists on
3,776 held-out test images. Source, split, configuration, environment, model
checkpoints, training histories, timings and individual predictions are saved.

Best observed finalist: frozen ImageNet MobileNetV2.
Test accuracy: 0.913135593220339; test macro-F1: 0.9127967376448718.
The scratch MobileNet early-stopped after four epochs and restored epoch 1.
It predicted Tomato Early blight for every test image; this failed control
is retained and discussed in the report, with no convergence claim.

metrics_verification.json independently reconstructs all five confusion
matrices and summary/per-class metrics from saved predictions. All 3,776
test rows and true labels match the prepared manifest for each model.
All checks passed, with SHA-256 hashes for the 32 audited source files.

software_validation.txt records 45 passing software tests (43 in the full
suite and two subsequently added notebook checks). Those tests use
temporary synthetic fixtures; their scores are not research results.
Use a separate output directory for pilots, changed settings and new seeds.
