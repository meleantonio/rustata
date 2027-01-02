//! The check that a fit that is put back leaves what the fit itself leaves: see
//! [`super::are_checked`]. A difference is a panic.

use super::super::watch::same_results;
use super::super::{ReturnStore, SessionError, StataSession};
use super::{Fit, Kind};
use crate::dataset::{DatasetEpochs, LabelSizes, StataDataset};
use crate::estimation::estimability::DesignAliasSnapshot;

/// Which marks of changes are others now.
fn renewed(before: DatasetEpochs, after: DatasetEpochs) -> [bool; 3] {
    [
        before.data() != after.data(),
        before.structure() != after.structure(),
        before.schema() != after.schema(),
    ]
}

fn without_later(results: &ReturnStore) -> ReturnStore {
    let mut results = results.clone();
    results.scalars.leave_later_out();
    results
}

fn assert_same_text(what: &str, fit: &Fit, put_back: &str, computed: &str) {
    if put_back == computed {
        return;
    }
    let same = put_back.bytes().zip(computed.bytes());
    let mut place = same.take_while(|(a, b)| a == b).count().saturating_sub(60);
    while !put_back.is_char_boundary(place) || !computed.is_char_boundary(place) {
        place -= 1;
    }
    let part = |text: &str| text[place..].chars().take(300).collect::<String>();
    panic!(
        "{what} of the kept fit `{}` differs:\nput back: ...{}\ncomputed: ...{}",
        fit.text,
        part(put_back),
        part(computed)
    );
}

fn assert_same_results(what: &str, fit: &Fit, put_back: &ReturnStore, computed: &ReturnStore) {
    let name = |results: &ReturnStore| results.scalars.later().map(|(name, _)| name.to_string());
    assert_eq!(name(put_back), name(computed), "{what} of `{}`", fit.text);
    if !same_results(&without_later(put_back), &without_later(computed)) {
        let text = |results: &ReturnStore| format!("{:?}", without_later(results));
        assert_same_text(what, fit, &text(put_back), &text(computed));
        panic!("{what} of the kept fit `{}` differs in its bits", fit.text);
    }
}

fn assert_same_data(fit: &Fit, put_back: &StataDataset, computed: &StataDataset) {
    let text = &fit.text;
    assert!(
        put_back.has_shape(&computed.shape(&mut LabelSizes::default()), |_| false),
        "the shape of the data after `{text}`"
    );
    assert!(
        put_back.tokens_unnoted().eq(computed.tokens_unnoted()),
        "the cells of the data after `{text}`"
    );
    assert_eq!(
        put_back.active_sample_unnoted(),
        computed.active_sample_unnoted(),
        "e(sample) of `{text}`"
    );
    assert_eq!(
        put_back.small_marks(),
        computed.small_marks(),
        "the marks of the data after `{text}`"
    );
}

fn assert_same_snapshot(fit: &Fit, put_back: &DesignAliasSnapshot, computed: &DesignAliasSnapshot) {
    let text = &fit.text;
    let names = |snapshot: &DesignAliasSnapshot| -> Vec<(String, u128)> {
        let columns = snapshot.columns.iter();
        columns
            .map(|(name, cells)| (name.clone(), cells.fingerprint()))
            .collect()
    };
    assert_eq!(put_back.n_obs, computed.n_obs, "{text}");
    assert_eq!(names(put_back), names(computed), "{text}");
    assert_eq!(put_back.esample, computed.esample, "{text}");
    let bits = |snapshot: &DesignAliasSnapshot| -> Option<Vec<u64>> {
        let weights = snapshot.weights.as_ref()?;
        Some(weights.iter().map(|weight| weight.to_bits()).collect())
    };
    assert_eq!(bits(put_back), bits(computed), "the weights of `{text}`");
}

impl StataSession {
    /// A copy of this session, with the output of its own so far.
    fn copy_for_check(&mut self) -> Self {
        let mut copy = self.copy_for_runs();
        copy.output_buffer = self.output_buffer.clone();
        copy
    }

    /// [`Self::put_back_fit`], after which everything must be as `run` leaves it.
    pub(crate) fn put_back_and_check(
        &mut self,
        fit: &Fit,
        run: impl FnOnce(&mut Self) -> Result<(), SessionError>,
    ) -> Result<(), SessionError> {
        let mut computed = self.copy_for_check();
        if let Err(error) = run(&mut computed) {
            // Only a break is no fault: it can come in the middle of one, and not of the other. Some
            // commands tell of it in words of their own.
            let is_break = error.is_interrupted() || self.cancel_token().is_cancelled();
            let text = &fit.text;
            assert!(is_break, "the kept fit `{text}`: {error}");
            return Err(error);
        }
        self.put_back_and_compare(fit, &computed, true)
    }

    /// [`Self::record_fit`]. What was kept is put back at once in a copy of the session from before,
    /// so that each fit of each test shows whether that leaves the same.
    pub(crate) fn record_and_check_fit(
        &mut self,
        text: &str,
        kind: Kind,
        run: impl FnOnce(&mut Self) -> Result<(), SessionError>,
    ) -> Result<(), SessionError> {
        let mut before = self.copy_for_check();
        if let Some(fit) = self.record_fit(text, kind, run)? {
            before.put_back_and_compare(&fit, self, false)?;
        }
        Ok(())
    }

    /// `computed` was the same session, before it ran the fit.
    fn put_back_and_compare(
        &mut self,
        fit: &Fit,
        computed: &Self,
        with_later: bool,
    ) -> Result<(), SessionError> {
        let before = self.dataset.epochs_to_compare();
        let margins_runs = self.margins_runs.number();
        let temporary = self.dataset.temporary_mark();
        let beside = self.dataset.token_beside_samples();
        self.put_back_fit(fit)?;
        let text = &fit.text;
        assert_same_results("r()", fit, &self.r_returns, &computed.r_returns);
        assert_same_results("e()", fit, &self.e_returns, &computed.e_returns);
        assert_same_results("s()", fit, &self.s_returns, &computed.s_returns);
        let later = fit.left.as_ref().and_then(|left| left.later.as_ref());
        if with_later && let Some((name, planned)) = later {
            // Worked out twice, and for nobody else: others would find the number known.
            let number = |data: &StataDataset| planned.anew().number(data).unwrap().read();
            let theirs = computed.e_returns.scalars.get(name);
            assert_eq!(
                Some(&number(&self.dataset)),
                theirs,
                "e({name}) of `{text}`"
            );
        }
        let estimates = |session: &Self| {
            let estimates = session.active_estimation.as_ref().expect("a fit has some");
            // A number in this text is the shortest one that stands for its bits.
            let text = format!("{:?}", estimates.without_data());
            (text, estimates.esample.clone())
        };
        let (own, theirs) = (estimates(self), estimates(computed));
        assert_same_text("the estimates", fit, &own.0, &theirs.0);
        assert!(own.1 == theirs.1, "the sample in the estimates of `{text}`");
        let snapshot = |session: &Self| {
            let estimates = session.active_estimation.as_ref();
            estimates.and_then(|estimates| estimates.design.alias_snapshot.clone())
        };
        match (snapshot(self), snapshot(computed)) {
            (None, None) => {}
            (Some(own), Some(theirs)) => assert_same_snapshot(fit, &own, &theirs),
            _ => panic!("only one of the snapshots of `{text}`"),
        }
        assert_same_data(fit, &self.dataset, &computed.dataset);
        assert_eq!(
            renewed(before, self.dataset.epochs_to_compare()),
            renewed(before, computed.dataset.epochs_to_compare()),
            "the marks of changes of `{text}`"
        );
        assert_eq!(
            self.dataset.temporary_mark() == temporary,
            computed.dataset.temporary_mark() == temporary,
            "the mark of temporary variables of `{text}`"
        );
        assert_eq!(
            beside == self.dataset.token_beside_samples(),
            beside == computed.dataset.token_beside_samples(),
            "the mark of changes beside the sample of `{text}`"
        );
        assert_same_text(
            "what `etable` shows",
            fit,
            &format!("{:?}", self.displayed_etable),
            &format!("{:?}", computed.displayed_etable),
        );
        let run = |session: &Self| {
            let is_new = session.margins_runs.number() != margins_runs;
            let run = session.margins_runs.last().filter(|_| is_new);
            run.map_or_else(String::new, |run| run.text_to_compare())
        };
        assert_same_text("the run of `margins`", fit, &run(self), &run(computed));
        let small = |session: &Self| {
            let grace = session.r_returns_etable_grace;
            (session.last_rc, grace, session.estimation_generation)
        };
        assert_eq!(
            small(self),
            small(computed),
            "_rc or the number of the estimates of `{text}`"
        );
        assert_eq!(self.test_constraints, computed.test_constraints, "{text}");
        assert_eq!(
            self.sort_stream.unnoted(),
            computed.sort_stream.unnoted(),
            "the random numbers of `sort` after `{text}`"
        );
        assert!(*self.rng.borrow() == *computed.rng.borrow(), "{text}");
        assert!(
            self.fit_settings() == computed.fit_settings(),
            "the settings after `{text}`"
        );
        assert_same_text(
            "the output",
            fit,
            self.output_buffer.as_str(),
            computed.output_buffer.as_str(),
        );
        Ok(())
    }
}
