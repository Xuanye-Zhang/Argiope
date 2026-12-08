use serde::Deserialize;

pub type Round = u32;
pub type AuthorityIndex = u32;
pub type Epoch = u64;
pub type BlockTimestampMs = u64;
pub type CommitIndex = u32;
pub type TransactionIndex = u16;

#[derive(Deserialize, Clone, Copy)]
pub struct BlockDigest([u8; 32]);

#[derive(Deserialize, Clone, Copy)]
pub struct BlockRef {
    pub round: Round,
    pub author: AuthorityIndex,
    digest: BlockDigest,
}

#[derive(Deserialize)]
pub struct Transaction {
    pub data: Vec<u8>,
}

#[derive(Deserialize)]
pub struct CommitDigest([u8; 32]);

#[derive(Deserialize)]
pub struct CommitVote {
    pub index: CommitIndex,
    digest: CommitDigest,
}

#[derive(Deserialize)]
pub enum MisbehaviorProof {
    InvalidBlock(#[allow(dead_code)] BlockRef),
}

#[derive(Deserialize)]
pub struct MisbehaviorReport {
    target: AuthorityIndex,
    proof: MisbehaviorProof,
}

#[derive(Deserialize)]
pub struct BlockTransactionVotes {
    #[allow(dead_code)]
    block_ref: BlockRef,
    #[allow(dead_code)]
    rejects: Vec<TransactionIndex>,
}

#[derive(Deserialize)]
pub struct BlockV1 {
    epoch: Epoch,
    round: Round,
    author: AuthorityIndex,
    timestamp_ms: BlockTimestampMs,
    ancestors: Vec<BlockRef>,
    transactions: Vec<Transaction>,
    pub commit_votes: Vec<CommitVote>,
    misbehavior_reports: Vec<MisbehaviorReport>,
}

#[derive(Deserialize)]
pub struct BlockV2 {
    epoch: Epoch,
    round: Round,
    author: AuthorityIndex,
    #[allow(dead_code)]
    timestamp_ms: BlockTimestampMs,
    ancestors: Vec<BlockRef>,
    transactions: Vec<Transaction>,
    #[allow(dead_code)]
    transaction_votes: Vec<BlockTransactionVotes>,
    #[allow(dead_code)]
    pub commit_votes: Vec<CommitVote>,
    #[allow(dead_code)]
    misbehavior_reports: Vec<MisbehaviorReport>,
}

#[derive(Deserialize)]
pub struct BlockV3 {
    epoch: Epoch,
    round: Round,
    author: AuthorityIndex,
    #[allow(dead_code)]
    timestamp_ms: BlockTimestampMs,
    ancestors: Vec<BlockRef>,
    transactions: Vec<Transaction>,
    #[allow(dead_code)]
    transaction_votes: Vec<BlockTransactionVotes>,
    #[allow(dead_code)]
    transaction_votes_cutoff_round: Round,
    #[allow(dead_code)]
    commit_votes: Vec<CommitVote>,
    #[allow(dead_code)]
    misbehavior_reports: Vec<MisbehaviorReport>,
}

#[derive(Deserialize)]
pub enum Block {
    V1(BlockV1),
    V2(BlockV2),
    V3(BlockV3),
}

#[derive(Deserialize)]
pub struct SignedBlock {
    pub inner: Block,
    signature: Vec<u8>,
}

pub fn parse_block_value(value_bytes: &[u8]) -> bcs::Result<SignedBlock> {
    let inner_bytes: Vec<u8> = bcs::from_bytes(value_bytes)?;
    bcs::from_bytes(&inner_bytes)
}

/// A commit as Mysticeti stores it in the "commits" column family (consensus/core/src/commit.rs).
#[derive(Deserialize)]
pub struct CommitV1 {
    /// First commit after genesis has index 1, then +1 per commit.
    pub index: CommitIndex,
    #[allow(dead_code)]
    previous_digest: CommitDigest,
    pub timestamp_ms: BlockTimestampMs,
    /// The committed leader.
    pub leader: BlockRef,
    /// The committed blocks (the leader's not yet committed causal history), in commit order.
    pub blocks: Vec<BlockRef>,
}

#[derive(Deserialize)]
pub enum Commit {
    V1(CommitV1),
}

/// Same wrapping as blocks: the store keeps the BCS-serialized commit as Bytes.
pub fn parse_commit_value(value_bytes: &[u8]) -> bcs::Result<Commit> {
    let inner_bytes: Vec<u8> = bcs::from_bytes(value_bytes)?;
    bcs::from_bytes(&inner_bytes)
}

pub struct BlockMetrics {
    pub total_size_kb: f64,
    pub num_references: u32,
    pub references_size_kb: f64,
    pub num_transactions: u32,
    pub payload_size_kb: f64,
    pub overlap: i64,
    pub round: u32,
    pub per_tx_size: u32,
    pub bitmap_size: u32,
    pub act_num_transactions: u32,
}

pub fn common_fields(
    b: &Block,
) -> (
    Round,
    AuthorityIndex,
    &Vec<BlockRef>,
    &Vec<Transaction>,
    BlockTimestampMs,
    &'static str,
) {
    match b {
        Block::V1(b) => (b.round, b.author, &b.ancestors, &b.transactions, b.timestamp_ms, "V1"),
        Block::V2(b) => (b.round, b.author, &b.ancestors, &b.transactions, b.timestamp_ms, "V2"),
        Block::V3(b) => (b.round, b.author, &b.ancestors, &b.transactions, b.timestamp_ms, "V3"),
    }
}