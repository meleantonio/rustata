//! The effects of the groups that a fit absorbed. Only a `predict` that asks for them reads them, so a
//! fit leaves them as they come: the cells of the group variable, and the effects beside them.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::ops::Deref;
use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::{FeGroupKey, FeKeyAtom, number_bits, str_cell_text};
use crate::dataset::{ColumnData, FxBuildHasher, StataNum};
use crate::session::json_form::number_map;

/// The effect of each group. It reads as a map from the key of the group, and is saved as one.
///
/// Copies share it. The map has a key on the heap for every group, so after [`Self::from_cells`] it is
/// only made when somebody reads it.
#[derive(Clone, Default)]
pub struct GroupEffects(Arc<Effects>);

#[derive(Default)]
struct Effects {
    cells: Option<Cells>,
    map: OnceLock<BTreeMap<FeGroupKey, f64>>,
}

/// The value of the group variable for each effect.
struct Cells {
    groups: ColumnData,
    effects: Vec<f64>,
}

impl GroupEffects {
    /// The effects of the groups that the cells of one variable name. A missing cell names none, and
    /// of several cells with the same key the first one counts.
    pub(crate) fn from_cells(groups: ColumnData, effects: Vec<f64>) -> Self {
        Self(Arc::new(Effects {
            cells: Some(Cells { groups, effects }),
            map: OnceLock::new(),
        }))
    }

    /// About how much memory this takes, also after somebody has read it as a map.
    pub(crate) fn bytes(&self) -> usize {
        let groups = match &self.0.cells {
            Some(cells) => cells.groups.bytes() + size_of_val(cells.effects.as_slice()),
            None => 0,
        };
        let keys = self.0.cells.as_ref().map(|cells| cells.effects.len());
        groups + 100 * keys.unwrap_or_else(|| self.len())
    }

    /// Whether no group has an effect. Asks the cells, as this needs no map.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        match &self.0.cells {
            Some(Cells { groups, effects }) => {
                (0..effects.len()).all(|at| FeKeyAtom::from_cell(groups, at).is_none())
            }
            None => (**self).is_empty(),
        }
    }

    /// The effects of the groups of a single numeric variable, by [`number_bits`].
    pub(super) fn by_number(&self) -> HashMap<u64, f64, FxBuildHasher> {
        if let Some(Cells { groups, effects }) = &self.0.cells {
            let cells = effects.iter().enumerate();
            return first_of_each(cells.filter_map(|(at, &effect)| match groups.get_num(at) {
                Some(StataNum::Finite(v)) if v.is_finite() => Some((number_bits(v), effect)),
                _ => None,
            }));
        }
        first_of_each(self.single_atoms().filter_map(|(atom, effect)| {
            let number = match atom {
                FeKeyAtom::Int(int) => *int as f64,
                FeKeyAtom::FloatBits(bits) => f64::from_bits(*bits),
                FeKeyAtom::Str(_) => return None,
            };
            // Only keys that a cell can have.
            (FeKeyAtom::from_number(number).as_ref() == Some(atom))
                .then(|| (number_bits(number), effect))
        }))
    }

    /// The effects of the groups of a single text variable, by [`str_cell_text`].
    pub(super) fn by_text(&self) -> HashMap<Cow<'_, str>, f64, FxBuildHasher> {
        if let Some(Cells {
            groups: ColumnData::Str(texts),
            effects,
        }) = &self.0.cells
        {
            let cells = effects.iter().enumerate();
            return first_of_each(
                cells.filter_map(|(at, &effect)| Some((str_cell_text(texts, at)?, effect))),
            );
        }
        first_of_each(self.single_atoms().filter_map(|(atom, effect)| match atom {
            FeKeyAtom::Str(text) => Some((Cow::Borrowed(text.as_str()), effect)),
            _ => None,
        }))
    }

    /// The keys that have a single part.
    fn single_atoms(&self) -> impl Iterator<Item = (&FeKeyAtom, f64)> {
        (self.iter()).filter_map(
            |(FeGroupKey::Tuple(atoms), &effect)| match atoms.as_slice() {
                [atom] => Some((atom, effect)),
                _ => None,
            },
        )
    }
}

fn first_of_each<K: std::hash::Hash + Eq>(
    pairs: impl Iterator<Item = (K, f64)>,
) -> HashMap<K, f64, FxBuildHasher> {
    let most = pairs.size_hint().1.unwrap_or(0);
    let mut found = HashMap::with_capacity_and_hasher(most, FxBuildHasher::default());
    for (key, effect) in pairs {
        found.entry(key).or_insert(effect);
    }
    found
}

impl Cells {
    fn to_map(&self) -> BTreeMap<FeGroupKey, f64> {
        let mut map = BTreeMap::new();
        for (at, &effect) in self.effects.iter().enumerate() {
            if let Some(atom) = FeKeyAtom::from_cell(&self.groups, at) {
                map.entry(FeGroupKey::Tuple(vec![atom])).or_insert(effect);
            }
        }
        map
    }
}

impl Deref for GroupEffects {
    type Target = BTreeMap<FeGroupKey, f64>;

    fn deref(&self) -> &Self::Target {
        let Effects { cells, map } = &*self.0;
        map.get_or_init(|| cells.as_ref().map(Cells::to_map).unwrap_or_default())
    }
}

impl From<BTreeMap<FeGroupKey, f64>> for GroupEffects {
    fn from(map: BTreeMap<FeGroupKey, f64>) -> Self {
        Self(Arc::new(Effects {
            cells: None,
            map: map.into(),
        }))
    }
}

impl PartialEq for GroupEffects {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl fmt::Debug for GroupEffects {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (**self).fmt(f)
    }
}

impl Serialize for GroupEffects {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        number_map::serialize(&**self, serializer)
    }
}

impl<'de> Deserialize<'de> for GroupEffects {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        number_map::deserialize::<FeGroupKey, D>(deserializer).map(Self::from)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{StataStorageType, StataValue, StrLValue};
    use crate::session::StataMissing;

    /// The cells as a column, with the effects 1, 2, 3, ...
    fn effects(kind: StataStorageType, cells: Vec<StataValue>) -> GroupEffects {
        let mut column = ColumnData::empty_of_type(kind, cells.len());
        let numbers = (1..=cells.len()).map(|at| at as f64).collect();
        for (row, cell) in cells.into_iter().enumerate() {
            column.set_value(row, cell).unwrap();
        }
        GroupEffects::from_cells(column, numbers)
    }

    /// The same effects, made from the map that they read as.
    fn from_map(effects: &GroupEffects) -> GroupEffects {
        BTreeMap::clone(effects).into()
    }

    #[test]
    fn numbers_are_found_as_through_the_map() {
        let finite = |v: f64| StataValue::Numeric(StataNum::Finite(v));
        let two63 = 9_223_372_036_854_775_808.0;
        let cells = vec![
            finite(-0.0),
            finite(2.5),
            StataValue::Numeric(StataNum::Missing(StataMissing::Dot)),
            finite(0.0),
            finite(two63),
            finite(-two63),
            finite(1e300),
            finite(-7.0),
            finite(2.5),
        ];
        let effects = effects(StataStorageType::Double, cells);
        let found = effects.by_number();
        assert_eq!(found, from_map(&effects).by_number());
        // `-0` is `0`, and the first of two equal cells counts.
        let wanted = [(0.0, 1.0), (2.5, 2.0), (two63, 5.0), (-two63, 6.0)];
        for (number, effect) in wanted {
            assert_eq!(found[&number_bits(number)], effect, "{number}");
        }
        assert_eq!((found.len(), effects.len()), (6, 6));
        assert!(effects.by_text().is_empty() && from_map(&effects).by_text().is_empty());
    }

    #[test]
    fn texts_are_found_as_through_the_map() {
        let bytes = |b: &[u8]| StataValue::StrBytes(b.to_vec());
        let cells = vec![
            bytes(b"b"),
            bytes(b""),
            bytes(b"\xff"),
            bytes(b"a "),
            bytes(b"b"),
        ];
        let texts = effects(StataStorageType::Str(4), cells);
        let found = texts.by_text();
        assert_eq!(found, from_map(&texts).by_text());
        assert_eq!((found.len(), found["b"], found["a "]), (3, 1.0, 4.0));
        assert_eq!(found[&crate::byte_text::bytes_to_text(b"\xff")], 3.0);
        assert!(texts.by_number().is_empty() && from_map(&texts).by_number().is_empty());

        // A `strL` that became a `str#` since the fit.
        let long = |v: StrLValue| StataValue::StrL(v);
        let cells = vec![
            long(StrLValue::Text("b".to_string())),
            long(StrLValue::Binary(b"b".to_vec())),
            long(StrLValue::Binary(b"\xff".to_vec())),
        ];
        let long = effects(StataStorageType::StrL, cells);
        assert_eq!(long.by_text(), from_map(&long).by_text());
        assert_eq!((long.by_text().len(), long.by_text()["b"]), (2, 1.0));
        assert!(long.by_number().is_empty());
    }

    #[test]
    fn effects_are_saved_and_compared_as_the_map() {
        let finite = |v: f64| StataValue::Numeric(StataNum::Finite(v));
        let cells = effects(StataStorageType::Int, vec![finite(3.0), finite(-1.0)]);
        let copy = cells.clone();
        assert!(!cells.is_empty());
        assert!(cells.0.map.get().is_none(), "nobody has read it yet");
        let text = serde_json::to_string(&cells).unwrap();
        assert_eq!(
            text,
            r#"[[{"Tuple":[{"Int":-1}]},2.0],[{"Tuple":[{"Int":3}]},1.0]]"#
        );
        assert_eq!(serde_json::to_string(&from_map(&cells)).unwrap(), text);
        assert!(copy.0.map.get().is_some(), "copies share it");
        let back: GroupEffects = serde_json::from_str(&text).unwrap();
        assert_eq!(back, copy);
        assert_ne!(back, GroupEffects::default());
        assert_eq!(format!("{back:?}"), format!("{:?}", BTreeMap::clone(&copy)));
        assert_eq!(
            serde_json::to_string(&GroupEffects::default()).unwrap(),
            "{}"
        );
        // No group: no effects at all, or only cells that name none.
        let missing = StataValue::Numeric(StataNum::Missing(StataMissing::Dot));
        for none in [vec![], vec![missing]] {
            let none = effects(StataStorageType::Int, none);
            assert!(none.is_empty() && from_map(&none).is_empty());
            assert_eq!(none.iter().next(), None);
        }
        assert!(!back.is_empty() && GroupEffects::default().is_empty());
        // An effect that is missing equals none, not even itself.
        let nan = GroupEffects::from_cells(ColumnData::from_finite_doubles([1.0]), vec![f64::NAN]);
        assert_ne!(nan, nan.clone());
    }
}
