//! The groups of a `by` call of a `byable(recall)` program.
//!
//! Black-box Stata 19.5: a temporary variable holds the number of its group for every row, and
//! `` `_byindex' `` is its name inside the program. So a program may sort, drop and add rows: the
//! marks of the later groups follow the rows, and new rows belong to no group.

use std::ops::Range;

use crate::commands::gtools::ordinal_suffix;
use crate::dataset::{ColumnData, PackedCol, PackedLong, StataNum, StataVariable};
use crate::session::{SessionError, StataSession};

/// The rows of the group for which the program runs.
#[derive(Debug, Clone)]
pub(crate) struct GroupRows {
    /// The temporary variable.
    pub variable: String,
    /// The number of the group, from 1.
    number: usize,
    /// The state of the variable's cells to which `range` belongs.
    cells: u64,
    /// The rows, if they stand side by side.
    range: Option<Range<usize>>,
}

/// What `mark` and `marksample` take of the rows of a group.
pub(crate) enum MarkedGroup {
    Range(Range<usize>),
    /// Whether each row belongs to the group.
    Mask(Vec<bool>),
}

impl GroupRows {
    /// The rows as they are now. That takes no look at the data as long as no row has come, gone
    /// or moved.
    ///
    /// Black-box Stata 19.5: the local `_byindex`, which the program may have changed, names the
    /// variable with the numbers, and that one has to be a `long` or a `double`.
    pub(crate) fn now(&self, session: &StataSession) -> Result<MarkedGroup, SessionError> {
        let name = session.local_macro("_byindex").unwrap_or_default();
        let numbers = session.dataset().variable(name);
        let numbers = numbers.ok_or_else(|| no_marker(name))?;
        if !matches!(numbers.data(), ColumnData::Long(_) | ColumnData::Double(_)) {
            let text = format!("by marker variable {name} must be long or double");
            return Err(SessionError::runtime(197, text));
        }
        if let Some(range) = &self.range
            && numbers.cells_epoch() == self.cells
        {
            return Ok(MarkedGroup::Range(range.clone()));
        }
        let mut mask = vec![false; numbers.len()];
        for_each_number(numbers.data(), |row, number| {
            mask[row] = number == self.number;
        });
        Ok(MarkedGroup::Mask(mask))
    }
}

/// Where the rows of a group are.
#[derive(Clone, Copy, Default)]
struct Place {
    first: usize,
    last: usize,
    rows: usize,
}

/// All groups, with the variable that holds their numbers.
pub(crate) struct NumberedGroups {
    variable: String,
    /// The state of the variable's cells to which `places` belongs.
    cells: u64,
    places: Vec<Place>,
}

impl NumberedGroups {
    /// Number the rows. `bounds` has the first row and the end of each group, in order.
    pub(crate) fn new(
        session: &mut StataSession,
        bounds: &[(usize, usize)],
    ) -> Result<Self, SessionError> {
        let mut numbers = Vec::with_capacity(session.dataset().n_obs());
        let mut places = Vec::with_capacity(bounds.len());
        for (number, &(start, end)) in (1..).zip(bounds) {
            numbers.resize(end, PackedLong::finite(number));
            places.push(Place {
                first: start,
                last: end.saturating_sub(1),
                rows: end - start,
            });
        }
        let variable = session.allocate_tempvar();
        let column = ColumnData::Long(PackedCol::from(numbers));
        let column = StataVariable::new(variable.clone(), column);
        let data = session.dataset_mut();
        data.add_variable_unchecked_valid(column)?;
        let cells = data.variables().last().map(|var| var.cells_epoch());
        Ok(Self {
            variable,
            cells: cells.unwrap_or_default(),
            places,
        })
    }

    /// The first row of a group, counted from 0, and all of its rows. `index` counts from 0, too.
    ///
    /// Black-box Stata 19.5: r(111) if the program dropped the rest of the group, the temporary
    /// variable or a `by` variable when it ran for the groups in front. `rc0` does not change that.
    pub(crate) fn find(
        &mut self,
        session: &StataSession,
        by_vars: &[String],
        index: usize,
    ) -> Result<(usize, GroupRows), SessionError> {
        let data = session.dataset();
        if let Some(name) = by_vars.iter().find(|name| data.variable(name).is_none()) {
            return Err(SessionError::runtime(
                111,
                format!("variable {name} not found"),
            ));
        }
        let numbers = data.variable(&self.variable);
        let numbers = numbers.ok_or_else(|| no_marker(&self.variable))?;
        if numbers.cells_epoch() != self.cells {
            self.cells = numbers.cells_epoch();
            self.places.fill(Place::default());
            for_each_number(numbers.data(), |row, number| {
                if let Some(place) = self.places.get_mut(number - 1) {
                    if place.rows == 0 {
                        place.first = row;
                    }
                    place.last = row;
                    place.rows += 1;
                }
            });
        }
        let Place { first, last, rows } = self.places[index];
        if rows == 0 {
            let number = index + 1;
            let ending = ordinal_suffix(number as f64);
            let text = format!("{number}{ending} by group not found");
            return Err(SessionError::runtime(111, text));
        }
        let range = (last - first + 1 == rows).then_some(first..last + 1);
        let rows = GroupRows {
            variable: self.variable.clone(),
            number: index + 1,
            cells: self.cells,
            range,
        };
        Ok((first, rows))
    }

    /// Drop the temporary variable. Black-box Stata 19.5: only from the current frame. It counts
    /// as one of the temporary variables of the calling program, whose end drops it elsewhere.
    pub(crate) fn finish(self, session: &mut StataSession) {
        if session.dataset().variable_index(&self.variable).is_some() {
            let _ = session.dataset_mut().remove_variable(&self.variable);
            session.forget_tempvar(&self.variable);
        }
    }
}

fn no_marker(name: &str) -> SessionError {
    SessionError::runtime(111, format!("by marker variable {name} not found"))
}

/// Call `f` with each row that belongs to a group, and the number of the group. The program may
/// have changed the variable: a number counts without its decimals (black-box Stata 19.5).
fn for_each_number(numbers: &ColumnData, mut f: impl FnMut(usize, usize)) {
    if let ColumnData::Long(cells) = numbers {
        for (row, cell) in cells.iter().enumerate() {
            // A missing value is a number above those of all groups.
            if let Ok(number @ 1..) = usize::try_from(cell.raw()) {
                f(row, number);
            }
        }
        return;
    }
    for row in 0..numbers.len() {
        if let Some(StataNum::Finite(number)) = numbers.get_num(row)
            && number >= 1.0
        {
            f(row, number as usize);
        }
    }
}
