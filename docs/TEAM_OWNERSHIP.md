# Team ownership and integration

## Participants

- @NK100-N (solo project; the instructor is invited as a repository
  collaborator for pull-request review)

## Shared core

As a solo project, @NK100-N owns the shared core:

- product contract and dataset card;
- data boundary;
- experiment pipeline;
- model selection and promotion;
- API, interface, and deployment;
- operations.

Pull requests go through branch protection and CI. The course asks single
authors to review their own work, so every pull request carries a self-review
before it is merged. The review is a comment that records what was checked:
the mathematics against the code, tests, leakage, and documentation.

## Individual vertical slices

**@NK100-N: renovation value estimation and comparable-home evidence.**

- **User need:** a homeowner comparing renovation options for their own house.
- **Owned interfaces:**
  - Ames data adapter and filters;
  - student implementations under `src/dsm_project/algorithms/student/`;
  - upgrade-difference estimator;
  - comparable-home retrieval;
  - prediction API and web form.
- **Tests, documentation, and operations:** recorded per pull request.

## Integration and conflict history

- **Classification target.** Neighborhood premium was chosen over a fixed
  price threshold, so that the classifier learns what separates homes *within*
  an area. See [`decisions/0001-project-scope.md`](decisions/0001-project-scope.md).
- **Price model.** The neural network had the best cross-validated mean, but
  the contract's one-SD rule promoted gradient boosting (#28).
- **Stacked pull requests.** Each algorithm built on the previous branch. A
  speed fix to the tree split search (#18) was merged upward through the stack
  rather than force-pushed.

## Maintenance responsibility

@NK100-N investigates defects in every component through final review.
