"""In-process asynchronous job queue abstraction for CricLens video analyses."""

from abc import ABC, abstractmethod
import asyncio
from datetime import datetime, timezone
import logging
from typing import Dict, Literal, Optional
import uuid

from criclens_contracts.models import (
    AssessmentResult,
    CanonicalSequence,
    CaptureMetadata,
    FeatureBundle,
    FeedbackReport,
    PhaseSegmentation,
)
from criclens_contracts.protocols import AssessmentService, PerceptionService

logger = logging.getLogger(__name__)

JobStatus = Literal["pending", "processing", "completed", "failed"]


class AnalysisJob:
    """Represents a submitted stroke video analysis request."""

    def __init__(
        self,
        job_id: str,
        video_path: str,
        metadata: CaptureMetadata,
    ) -> None:
        self.id = job_id
        self.video_path = video_path
        self.metadata = metadata
        self.status: JobStatus = "pending"
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.error_message: Optional[str] = None

        # Output payloads
        self.canonical_sequence: Optional[CanonicalSequence] = None
        self.segmentation: Optional[PhaseSegmentation] = None
        self.feature_bundle: Optional[FeatureBundle] = None
        self.assessment_result: Optional[AssessmentResult] = None
        self.feedback_report: Optional[FeedbackReport] = None
        self.overlay_path: Optional[str] = None


class JobQueue(ABC):
    """Abstract interface for analysis job queuing."""

    @abstractmethod
    def enqueue(self, video_path: str, metadata: CaptureMetadata) -> str:
        """Enqueue a video for processing and return job ID."""
        pass

    @abstractmethod
    def get_job(self, job_id: str) -> Optional[AnalysisJob]:
        """Fetch job state by ID."""
        pass


class InProcessJobQueue(JobQueue):
    """Thread-safe, in-process asynchronous task queue."""

    def __init__(
        self,
        perception_service: PerceptionService,
        assessment_service: AssessmentService,
    ) -> None:
        self.perception_service = perception_service
        self.assessment_service = assessment_service
        self._jobs: Dict[str, AnalysisJob] = {}
        self._queue: asyncio.Queue[AnalysisJob] = asyncio.Queue()
        self._worker_task: Optional[asyncio.Task[None]] = None
        self._running = False

    def start_worker(self) -> None:
        """Starts background worker if not already running."""
        if not self._running:
            self._running = True
            self._worker_task = asyncio.create_task(self._process_queue())
            logger.info("InProcessJobQueue worker started.")

    async def stop_worker(self) -> None:
        """Stops background worker."""
        self._running = False
        if self._worker_task:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None
            logger.info("InProcessJobQueue worker stopped.")

    def enqueue(self, video_path: str, metadata: CaptureMetadata) -> str:
        job_id = str(uuid.uuid4())
        job = AnalysisJob(job_id=job_id, video_path=video_path, metadata=metadata)
        self._jobs[job_id] = job
        self._queue.put_nowait(job)
        logger.info("Enqueued analysis job: %s", job_id)
        return job_id

    def get_job(self, job_id: str) -> Optional[AnalysisJob]:
        return self._jobs.get(job_id)

    async def _process_queue(self) -> None:
        while self._running:
            try:
                job = await self._queue.get()
                job.status = "processing"
                logger.info("Processing analysis job %s", job.id)

                try:
                    # Run perception
                    loop = asyncio.get_running_loop()
                    canon_seq, seg, bundle, overlay = await loop.run_in_executor(
                        None,
                        self.perception_service.process_video,
                        job.video_path,
                        job.metadata,
                    )
                    job.canonical_sequence = canon_seq
                    job.segmentation = seg
                    job.feature_bundle = bundle
                    job.overlay_path = overlay

                    # Run assessment
                    res, rep = await loop.run_in_executor(
                        None,
                        self.assessment_service.assess,
                        bundle,
                        job.metadata,
                    )
                    job.assessment_result = res
                    job.feedback_report = rep
                    job.status = "completed"
                    logger.info("Completed analysis job %s successfully", job.id)
                except Exception as e:
                    logger.exception("Job %s execution failed: %s", job.id, e)
                    job.status = "failed"
                    job.error_message = str(e)
                finally:
                    self._queue.task_done()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Job queue loop error: %s", e)
                await asyncio.sleep(0.5)
