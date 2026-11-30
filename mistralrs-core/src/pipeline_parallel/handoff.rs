use std::num::NonZeroUsize;

use candle_core::DType;
use thiserror::Error;

/// Every field row is a multiple of this, so the copy kernels move whole 16-byte units and fields start aligned.
pub const HANDOFF_ALIGN: usize = 16;
/// Slot payloads start on this boundary inside a mailbox buffer.
pub const SLOT_ALIGN: usize = 256;
/// Bytes of the per-slot header; one cache line pair so the flag never shares a line with payload.
pub const MAILBOX_HEADER_BYTES: usize = 128;
/// Bytes of the per-slot status the receiver's wait kernel writes.
pub const MAILBOX_STATUS_BYTES: usize = 64;
/// Marks a mailbox slot that no payload ever completed.
pub const EMPTY_SEQ: u64 = 0;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum HandoffError {
    #[error("a handoff spec needs at least one field")]
    NoFields,
    #[error("handoff field `{0}` is declared twice")]
    DuplicateField(&'static str),
    #[error("handoff field `{0}` has no elements per row")]
    EmptyField(&'static str),
    #[error("handoff field `{0}` must take a multiple of {HANDOFF_ALIGN} bytes per row")]
    UnalignedRow(&'static str),
    #[error("{rows} rows exceed the mailbox capacity of {capacity} rows")]
    OverCapacity { rows: usize, capacity: usize },
    #[error("handoff carries {got} fields where the spec has {expected}")]
    FieldCount { expected: usize, got: usize },
    #[error("handoff field `{name}` holds {got} bytes where {expected} were expected")]
    FieldBytes {
        name: &'static str,
        expected: usize,
        got: usize,
    },
}

/// One tensor a stage passes on, described per row of the step; for example hidden states of one token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HandoffField {
    pub name: &'static str,
    pub dtype: DType,
    pub row_elems: usize,
}

impl HandoffField {
    pub fn row_bytes(&self) -> usize {
        self.row_elems * self.dtype.size_in_bytes()
    }

    pub fn bytes(&self, rows: usize) -> usize {
        rows * self.row_bytes()
    }
}

/// What a stage hands to the next one for every row of a step; both neighbours build it from the same model code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandoffSpec {
    fields: Vec<HandoffField>,
}

fn align_up(value: usize, align: usize) -> usize {
    value.div_ceil(align) * align
}

impl HandoffSpec {
    pub fn new(fields: Vec<HandoffField>) -> Result<Self, HandoffError> {
        if fields.is_empty() {
            return Err(HandoffError::NoFields);
        }
        for (i, field) in fields.iter().enumerate() {
            if field.row_elems == 0 {
                return Err(HandoffError::EmptyField(field.name));
            }
            if field.row_bytes() % HANDOFF_ALIGN != 0 {
                return Err(HandoffError::UnalignedRow(field.name));
            }
            if fields[..i].iter().any(|other| other.name == field.name) {
                return Err(HandoffError::DuplicateField(field.name));
            }
        }
        Ok(Self { fields })
    }

    /// The common case: one `[rows, row_elems]` tensor of hidden states.
    pub fn hidden(dtype: DType, row_elems: usize) -> Result<Self, HandoffError> {
        Self::new(vec![HandoffField {
            name: "hidden",
            dtype,
            row_elems,
        }])
    }

    pub fn fields(&self) -> &[HandoffField] {
        &self.fields
    }

    /// Byte offset of every field inside a payload of `rows` rows, then the payload's total bytes.
    pub fn layout(&self, rows: usize) -> (Vec<usize>, usize) {
        let mut offsets = Vec::with_capacity(self.fields.len());
        let mut end = 0;
        for field in &self.fields {
            offsets.push(end);
            end += field.bytes(rows);
        }
        (offsets, end)
    }

    pub fn payload_bytes(&self, rows: usize) -> usize {
        self.layout(rows).1
    }

    /// Checks one tensor's worth of bytes per field against `rows`.
    pub fn check_field_bytes(&self, rows: usize, bytes: &[usize]) -> Result<(), HandoffError> {
        if bytes.len() != self.fields.len() {
            return Err(HandoffError::FieldCount {
                expected: self.fields.len(),
                got: bytes.len(),
            });
        }
        for (field, &got) in self.fields.iter().zip(bytes) {
            let expected = field.bytes(rows);
            if expected != got {
                return Err(HandoffError::FieldBytes {
                    name: field.name,
                    expected,
                    got,
                });
            }
        }
        Ok(())
    }
}

/// Sizes of a mailbox buffer holding `depth` slots of up to `max_rows` rows each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MailboxLayout {
    pub depth: usize,
    pub max_rows: usize,
    pub payload_capacity: usize,
    pub slot_stride: usize,
}

impl MailboxLayout {
    pub fn new(spec: &HandoffSpec, max_rows: usize, depth: NonZeroUsize) -> Self {
        let payload_capacity = align_up(spec.payload_bytes(max_rows), SLOT_ALIGN);
        Self {
            depth: depth.get(),
            max_rows,
            payload_capacity,
            slot_stride: MAILBOX_HEADER_BYTES + payload_capacity,
        }
    }

    /// Slots first, then one status record per slot that only the receiver writes.
    pub fn total_bytes(&self) -> usize {
        self.depth * (self.slot_stride + MAILBOX_STATUS_BYTES)
    }

    pub fn slot_of(&self, ticket: StageTicket) -> usize {
        usize::try_from(ticket.forward % self.depth as u64).expect("slot index fits usize")
    }

    pub fn header_offset(&self, slot: usize) -> usize {
        slot * self.slot_stride
    }

    pub fn payload_offset(&self, slot: usize) -> usize {
        self.header_offset(slot) + MAILBOX_HEADER_BYTES
    }

    pub fn status_offset(&self, slot: usize) -> usize {
        self.depth * self.slot_stride + slot * MAILBOX_STATUS_BYTES
    }

    pub fn check_rows(&self, rows: usize) -> Result<(), HandoffError> {
        if rows > self.max_rows {
            return Err(HandoffError::OverCapacity {
                rows,
                capacity: self.max_rows,
            });
        }
        Ok(())
    }
}

/// The header both sides of a mailbox slot agree on; the CUDA kernels mirror this layout field by field.
#[repr(C, align(128))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MailboxHeader {
    /// `forward + 1` of the payload that is complete in this slot, written last with release semantics.
    pub seq: u64,
    pub rows: u32,
    pub fields: u32,
    pub bytes: u64,
}

const _: () = assert!(size_of::<MailboxHeader>() == MAILBOX_HEADER_BYTES);

impl MailboxHeader {
    pub fn seq_for(ticket: StageTicket) -> u64 {
        ticket.forward + 1
    }
}

/// Which model forward a handoff or a token record belongs to; every stage counts the same forwards in the same order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StageTicket {
    pub forward: u64,
}

impl StageTicket {
    pub fn next(self) -> Self {
        Self {
            forward: self.forward + 1,
        }
    }
}

/// How many forwards a stage keeps in flight; the mailbox depth is the in-flight window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineSchedule {
    /// One forward travels the whole pipeline before the next starts.
    Lockstep,
    /// Stage k runs forward n while stage k + 1 runs forward n - 1, up to `depth` forwards in flight.
    Interleaved { depth: NonZeroUsize },
}

impl PipelineSchedule {
    pub fn depth(self) -> NonZeroUsize {
        match self {
            Self::Lockstep => NonZeroUsize::MIN,
            Self::Interleaved { depth } => depth,
        }
    }

    /// Whether the sender may write forward `forward` given the newest token record it has received.
    pub fn may_send(self, forward: u64, completed: u64) -> bool {
        forward < completed + self.depth().get() as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(name: &'static str, dtype: DType, row_elems: usize) -> HandoffField {
        HandoffField {
            name,
            dtype,
            row_elems,
        }
    }

    fn deepseek_like() -> HandoffSpec {
        HandoffSpec::new(vec![
            field("streams", DType::F32, 4 * 5120),
            field("pre_mix", DType::F32, 4),
        ])
        .unwrap()
    }

    #[test]
    fn rejects_empty_duplicate_and_zero_width_fields() {
        assert_eq!(HandoffSpec::new(vec![]), Err(HandoffError::NoFields));
        assert_eq!(
            HandoffSpec::new(vec![field("a", DType::F16, 8), field("a", DType::F16, 8)]),
            Err(HandoffError::DuplicateField("a"))
        );
        assert_eq!(
            HandoffSpec::new(vec![field("z", DType::F16, 0)]),
            Err(HandoffError::EmptyField("z"))
        );
        assert_eq!(
            HandoffSpec::new(vec![field("odd", DType::F16, 3)]),
            Err(HandoffError::UnalignedRow("odd"))
        );
    }

    #[test]
    fn layout_places_fields_back_to_back_on_aligned_offsets() {
        let spec = deepseek_like();
        let (offsets, total) = spec.layout(3);
        assert_eq!(offsets, vec![0, 3 * 4 * 5120 * 4]);
        assert_eq!(total, 3 * 4 * 5120 * 4 + 3 * 4 * 4);
        assert!(offsets.iter().all(|o| o % HANDOFF_ALIGN == 0));

        let mixed =
            HandoffSpec::new(vec![field("a", DType::F16, 8), field("b", DType::U8, 16)]).unwrap();
        let (offsets, total) = mixed.layout(5);
        assert_eq!(offsets, vec![0, 80]);
        assert_eq!(total, 160);
    }

    #[test]
    fn deepseek_per_token_handoff_matches_the_plan() {
        let spec = deepseek_like();
        assert_eq!(spec.fields()[0].row_bytes(), 80 * 1024);
        assert_eq!(spec.payload_bytes(1), 80 * 1024 + 16);
    }

    #[test]
    fn field_byte_checks_name_the_offender() {
        let spec = deepseek_like();
        assert_eq!(spec.check_field_bytes(2, &[2 * 80 * 1024, 2 * 16]), Ok(()));
        assert_eq!(
            spec.check_field_bytes(2, &[2 * 80 * 1024]),
            Err(HandoffError::FieldCount {
                expected: 2,
                got: 1
            })
        );
        assert_eq!(
            spec.check_field_bytes(2, &[2 * 80 * 1024, 31]),
            Err(HandoffError::FieldBytes {
                name: "pre_mix",
                expected: 32,
                got: 31
            })
        );
    }

    #[test]
    fn mailbox_slots_rotate_with_the_forward_counter() {
        let spec = HandoffSpec::hidden(DType::F16, 1024).unwrap();
        let layout = MailboxLayout::new(&spec, 64, NonZeroUsize::new(2).unwrap());
        assert_eq!(layout.payload_capacity, 64 * 2048);
        assert_eq!(layout.slot_stride, MAILBOX_HEADER_BYTES + 64 * 2048);
        assert_eq!(
            layout.total_bytes(),
            2 * (layout.slot_stride + MAILBOX_STATUS_BYTES)
        );
        assert_eq!(layout.status_offset(0), 2 * layout.slot_stride);
        assert_eq!(
            layout.status_offset(1),
            2 * layout.slot_stride + MAILBOX_STATUS_BYTES
        );
        let slots = (0..5)
            .map(|forward| layout.slot_of(StageTicket { forward }))
            .collect::<Vec<_>>();
        assert_eq!(slots, vec![0, 1, 0, 1, 0]);
        assert_eq!(layout.header_offset(1), layout.slot_stride);
        assert_eq!(
            layout.payload_offset(1),
            layout.slot_stride + MAILBOX_HEADER_BYTES
        );
        assert!(layout.header_offset(1).is_multiple_of(MAILBOX_HEADER_BYTES));
        assert!(layout.check_rows(64).is_ok());
        assert_eq!(
            layout.check_rows(65),
            Err(HandoffError::OverCapacity {
                rows: 65,
                capacity: 64
            })
        );
    }

    #[test]
    fn capacity_rounds_up_to_the_slot_alignment() {
        let spec = HandoffSpec::hidden(DType::F16, 8).unwrap();
        let layout = MailboxLayout::new(&spec, 5, NonZeroUsize::MIN);
        assert_eq!(layout.payload_capacity, SLOT_ALIGN);
        assert_eq!(layout.slot_stride % MAILBOX_HEADER_BYTES, 0);
    }

    #[test]
    fn header_sequence_is_one_past_the_forward() {
        assert_eq!(MailboxHeader::seq_for(StageTicket { forward: 0 }), 1);
        assert_ne!(MailboxHeader::seq_for(StageTicket::default()), EMPTY_SEQ);
        assert_eq!(StageTicket::default().next().forward, 1);
    }

    #[test]
    fn in_flight_window_follows_the_schedule_depth() {
        let lockstep = PipelineSchedule::Lockstep;
        assert!(lockstep.may_send(0, 0));
        assert!(!lockstep.may_send(1, 0));
        assert!(lockstep.may_send(1, 1));

        let two = PipelineSchedule::Interleaved {
            depth: NonZeroUsize::new(2).unwrap(),
        };
        assert!(two.may_send(0, 0) && two.may_send(1, 0));
        assert!(!two.may_send(2, 0));
        assert!(two.may_send(2, 1));
    }
}
