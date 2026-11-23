/// A borrowed field path relative to one parameter's optimizer state.
/// Field names follow the record schema, independent of Rust component type names.
/// Parents distinguish repeated instances of a component without allocating strings.
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub enum StatePath<'a> {
    /// The parameter state itself.
    Root,
    /// A named field within its parent state.
    Field {
        /// Enclosing state path.
        parent: &'a StatePath<'a>,
        /// Name used by the state record.
        name: &'static str,
    },
}

impl<'a> StatePath<'a> {
    /// Append a record field without allocating.
    pub fn field(&'a self, name: &'static str) -> Self {
        Self::Field { parent: self, name }
    }

    /// Compare a complete path with root-to-leaf record field names.
    pub fn matches(&self, fields: &[&str]) -> bool {
        self.fields_reversed().eq(fields.iter().rev().copied())
    }

    /// Iterate the field names from the leaf toward the parameter root.
    pub fn fields_reversed(&self) -> impl Iterator<Item = &'static str> + '_ {
        core::iter::successors(Some(self), |path| path.parent()).filter_map(Self::name)
    }
}

impl StatePath<'_> {
    fn parent(&self) -> Option<&Self> {
        match self {
            Self::Root => None,
            Self::Field { parent, .. } => Some(parent),
        }
    }
    fn name(&self) -> Option<&'static str> {
        match self {
            Self::Root => None,
            Self::Field { name, .. } => Some(name),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_components_have_distinct_record_paths() {
        let root = StatePath::Root;
        let left = root.field("left");
        let right = root.field("right");
        assert!(left.field("moment").matches(&["left", "moment"]));
        assert!(!right.field("moment").matches(&["left", "moment"]));
        assert!(!left.field("moment").matches(&["moment"]));
        assert!(root.matches(&[]));
    }
}
