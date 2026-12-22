
use anyhow::{ensure, Result};
use std::collections::{HashMap, VecDeque};

use crate::inference::GenerationState;

/// Lifecycle state of a generation request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RequestStatus {
    Waiting,
    Active,
    Completed,
    Cancelled,
    Failed,
}

/// A request submitted for text generation.
#[derive(Debug, Clone)]
pub struct GenerationRequest {
    pub id: u64,
    pub prompt: String,
    pub max_new_tokens: usize,
}

/// Manages request admission, lifecycle, and inference state.
pub struct Scheduler {
    waiting_queue: VecDeque<GenerationRequest>,
    active_requests: HashMap<u64, GenerationRequest>,

    // Stores the inference state of every active request.
    active_states: HashMap<u64, GenerationState>,

    completed_requests: HashMap<u64, RequestStatus>,
    history_order: VecDeque<u64>,
    max_history: usize,
    max_batch_size: usize,
    next_request_id: u64,
}

impl Scheduler {
    /// Create a scheduler with a default terminal history limit of 1024.
    pub fn new(max_batch_size: usize) -> Result<Self> {
        Self::new_with_history(max_batch_size, 1024)
    }

    /// Create a scheduler with a configurable terminal history limit.
    pub fn new_with_history(
        max_batch_size: usize,
        max_history: usize,
    ) -> Result<Self> {
        ensure!(
            max_batch_size > 0,
            "Maximum batch size must be greater than zero"
        );

        Ok(Self {
            waiting_queue: VecDeque::new(),
            active_requests: HashMap::new(),
            active_states: HashMap::new(),
            completed_requests: HashMap::new(),
            history_order: VecDeque::new(),
            max_history,
            max_batch_size,
            next_request_id: 1,
        })
    }

    /// Submit a new generation request.
    pub fn enqueue(
        &mut self,
        prompt: String,
        max_new_tokens: usize,
    ) -> Result<u64> {
        ensure!(!prompt.trim().is_empty(), "Prompt cannot be empty");

        ensure!(
            max_new_tokens > 0,
            "max_new_tokens must be greater than zero"
        );

        let id = self.next_request_id;

        self.next_request_id = self
            .next_request_id
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("Request ID limit reached"))?;

        self.waiting_queue.push_back(GenerationRequest {
            id,
            prompt,
            max_new_tokens,
        });

        Ok(id)
    }

    /// Admit waiting requests until active capacity is reached.
    pub fn admit_waiting(&mut self) -> Vec<GenerationRequest> {
        let available_slots = self
            .max_batch_size
            .saturating_sub(self.active_requests.len());

        let mut admitted = Vec::with_capacity(available_slots);

        for _ in 0..available_slots {
            let Some(request) = self.waiting_queue.pop_front() else {
                break;
            };

            self.active_requests
                .insert(request.id, request.clone());

            admitted.push(request);
        }

        admitted
    }

    /// Register the inference state of an admitted request.
    pub fn add_active_state(
        &mut self,
        state: GenerationState,
    ) -> Result<()> {
        let id = state.seq_id;

        ensure!(
            self.active_requests.contains_key(&id),
            "Cannot add inference state for a request that is not active"
        );

        ensure!(
            !self.active_states.contains_key(&id),
            "Inference state already exists for this request"
        );

        self.active_states.insert(id, state);

        Ok(())
    }

    /// Retrieve the inference state of one active request.
    pub fn get_active_state(
        &self,
        id: u64,
    ) -> Option<&GenerationState> {
        self.active_states.get(&id)
    }

    /// Retrieve mutable inference state for one active request.
    pub fn get_active_state_mut(
        &mut self,
        id: u64,
    ) -> Option<&mut GenerationState> {
        self.active_states.get_mut(&id)
    }

    /// Access all active inference states.
    pub fn active_states(
        &self,
    ) -> &HashMap<u64, GenerationState> {
        &self.active_states
    }

    /// Remove an inference state without completing the request.
    pub fn remove_active_state(
        &mut self,
        id: u64,
    ) -> Option<GenerationState> {
        self.active_states.remove(&id)
    }

    /// Mark an active request as completed.
    pub fn complete(&mut self, id: u64) -> Option<GenerationRequest> {
        let request = self.active_requests.remove(&id)?;

        self.active_states.remove(&id);
        self.record_terminal_status(id, RequestStatus::Completed);

        Some(request)
    }

    /// Mark an active request as failed.
    pub fn fail(&mut self, id: u64) -> Option<GenerationRequest> {
        let request = self.active_requests.remove(&id)?;

        self.active_states.remove(&id);
        self.record_terminal_status(id, RequestStatus::Failed);

        Some(request)
    }

    /// Cancel a waiting or active request.
    pub fn cancel(&mut self, id: u64) -> Option<GenerationRequest> {
        if let Some(position) =
            self.waiting_queue.iter().position(|r| r.id == id)
        {
            let request = self.waiting_queue.remove(position)?;

            self.record_terminal_status(id, RequestStatus::Cancelled);

            return Some(request);
        }

        let request = self.active_requests.remove(&id)?;

        self.active_states.remove(&id);
        self.record_terminal_status(id, RequestStatus::Cancelled);

        Some(request)
    }

    /// Record a terminal status and enforce the history limit.
    fn record_terminal_status(
        &mut self,
        id: u64,
        status: RequestStatus,
    ) {
        self.completed_requests.insert(id, status);
        self.history_order.push_back(id);

        while self.history_order.len() > self.max_history {
            if let Some(oldest_id) = self.history_order.pop_front() {
                self.completed_requests.remove(&oldest_id);
            }
        }
    }

    /// Retrieve the current lifecycle state of a request.
    pub fn status(&self, id: u64) -> Option<RequestStatus> {
        if self.waiting_queue.iter().any(|r| r.id == id) {
            return Some(RequestStatus::Waiting);
        }

        if self.active_requests.contains_key(&id) {
            return Some(RequestStatus::Active);
        }

        self.completed_requests.get(&id).cloned()
    }

    /// Retrieve an active request by ID.
    pub fn get_active_request(
        &self,
        id: u64,
    ) -> Option<&GenerationRequest> {
        self.active_requests.get(&id)
    }

    pub fn waiting_count(&self) -> usize {
        self.waiting_queue.len()
    }

    pub fn active_count(&self) -> usize {
        self.active_requests.len()
    }

    pub fn max_batch_size(&self) -> usize {
        self.max_batch_size
    }

    pub fn max_history(&self) -> usize {
        self.max_history
    }

    pub fn has_pending_work(&self) -> bool {
        !self.waiting_queue.is_empty()
            || !self.active_requests.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_zero_batch_size() {
        assert!(Scheduler::new(0).is_err());
    }

    #[test]
    fn rejects_invalid_requests() {
        let mut scheduler = Scheduler::new(2).unwrap();

        assert!(scheduler.enqueue("".to_string(), 10).is_err());
        assert!(scheduler.enqueue("   ".to_string(), 10).is_err());
        assert!(scheduler.enqueue("Hello".to_string(), 0).is_err());
    }

    #[test]
    fn assigns_unique_request_ids() {
        let mut scheduler = Scheduler::new(2).unwrap();

        let first = scheduler.enqueue("First".to_string(), 20).unwrap();
        let second = scheduler.enqueue("Second".to_string(), 30).unwrap();

        assert_ne!(first, second);
    }

    #[test]
    fn admits_requests_in_fifo_order() {
        let mut scheduler = Scheduler::new(2).unwrap();

        let first = scheduler.enqueue("First".to_string(), 20).unwrap();
        let second = scheduler.enqueue("Second".to_string(), 20).unwrap();
        let third = scheduler.enqueue("Third".to_string(), 20).unwrap();

        let admitted = scheduler.admit_waiting();

        assert_eq!(admitted.len(), 2);
        assert_eq!(admitted[0].id, first);
        assert_eq!(admitted[1].id, second);

        assert_eq!(scheduler.active_count(), 2);
        assert_eq!(scheduler.waiting_count(), 1);
        assert_eq!(scheduler.status(third), Some(RequestStatus::Waiting));
    }

    #[test]
    fn admits_more_requests_after_completion() {
        let mut scheduler = Scheduler::new(2).unwrap();

        let first = scheduler.enqueue("First".to_string(), 20).unwrap();
        scheduler.enqueue("Second".to_string(), 20).unwrap();
        let third = scheduler.enqueue("Third".to_string(), 20).unwrap();

        scheduler.admit_waiting();
        scheduler.complete(first);

        let admitted = scheduler.admit_waiting();

        assert_eq!(admitted.len(), 1);
        assert_eq!(admitted[0].id, third);
        assert_eq!(scheduler.active_count(), 2);
    }

    #[test]
    fn tracks_request_lifecycle() {
        let mut scheduler = Scheduler::new(2).unwrap();

        let id = scheduler.enqueue("Hello".to_string(), 20).unwrap();

        assert_eq!(scheduler.status(id), Some(RequestStatus::Waiting));

        scheduler.admit_waiting();

        assert_eq!(scheduler.status(id), Some(RequestStatus::Active));

        assert!(scheduler.complete(id).is_some());

        assert_eq!(scheduler.status(id), Some(RequestStatus::Completed));
    }

    #[test]
    fn tracks_failed_requests() {
        let mut scheduler = Scheduler::new(2).unwrap();

        let id = scheduler.enqueue("Hello".to_string(), 20).unwrap();

        scheduler.admit_waiting();
        assert!(scheduler.fail(id).is_some());

        assert_eq!(scheduler.status(id), Some(RequestStatus::Failed));
        assert_eq!(scheduler.active_count(), 0);
    }

    #[test]
    fn cancels_waiting_requests() {
        let mut scheduler = Scheduler::new(1).unwrap();

        let first = scheduler.enqueue("First".to_string(), 20).unwrap();
        let second = scheduler.enqueue("Second".to_string(), 20).unwrap();

        scheduler.admit_waiting();
        assert!(scheduler.cancel(second).is_some());

        assert_eq!(scheduler.status(second), Some(RequestStatus::Cancelled));
        assert_eq!(scheduler.status(first), Some(RequestStatus::Active));
    }

    #[test]
    fn cancels_active_requests() {
        let mut scheduler = Scheduler::new(2).unwrap();

        let id = scheduler.enqueue("Hello".to_string(), 20).unwrap();

        scheduler.admit_waiting();
        assert!(scheduler.cancel(id).is_some());

        assert_eq!(scheduler.status(id), Some(RequestStatus::Cancelled));
        assert_eq!(scheduler.active_count(), 0);
    }

    #[test]
    fn bounds_terminal_history() {
        let mut scheduler = Scheduler::new_with_history(2, 2).unwrap();

        let first = scheduler.enqueue("First".to_string(), 10).unwrap();
        let second = scheduler.enqueue("Second".to_string(), 10).unwrap();
        let third = scheduler.enqueue("Third".to_string(), 10).unwrap();

        scheduler.admit_waiting();
        scheduler.complete(first);

        let admitted = scheduler.admit_waiting();
        assert_eq!(admitted.len(), 1);
        assert_eq!(admitted[0].id, third);

        scheduler.complete(second);
        scheduler.complete(third);

        assert_eq!(scheduler.status(first), None);
        assert_eq!(scheduler.status(second), Some(RequestStatus::Completed));
        assert_eq!(scheduler.status(third), Some(RequestStatus::Completed));
    }

    #[test]
    fn reports_pending_work_correctly() {
        let mut scheduler = Scheduler::new(1).unwrap();

        assert!(!scheduler.has_pending_work());

        let id = scheduler.enqueue("Hello".to_string(), 10).unwrap();

        assert!(scheduler.has_pending_work());

        scheduler.admit_waiting();
        assert!(scheduler.has_pending_work());

        scheduler.complete(id);
        assert!(!scheduler.has_pending_work());
    }
}
