"""Domain detection for tasks."""
from ..shared.types import Domain, TaskType
from .task_analyzer import TaskFeatures


class DomainDetector:
    """Detects the domain and task type of a request."""
    
    # Domain keyword mappings
    DOMAIN_KEYWORDS = {
        Domain.SOFTWARE: [
            'code', 'function', 'api', 'database', 'server', 'deploy',
            'git', 'debug', 'test', 'class', 'method', 'variable',
            'python', 'javascript', 'java', 'typescript', 'rust', 'go',
            'frontend', 'backend', 'fullstack', 'devops', 'ci/cd'
        ],
        Domain.HARDWARE: [
            'cpu', 'gpu', 'ram', 'memory', 'processor', 'circuit',
            'arduino', 'raspberry', 'embedded', 'fpga', 'sensor',
            'microcontroller', 'chip', 'board', 'electronic'
        ],
        Domain.DATA: [
            'dataset', 'analytics', 'visualization', 'pandas', 'numpy',
            'machine learning', 'ml', 'ai', 'model', 'training',
            'statistics', 'regression', 'classification', 'clustering',
            'etl', 'pipeline', 'warehouse', 'sql', 'bigquery'
        ],
    }
    
    # Task type indicators
    TASK_TYPE_INDICATORS = {
        TaskType.GENERATION: ['create', 'write', 'generate', 'make', 'build'],
        TaskType.ANALYSIS: ['analyze', 'review', 'explain', 'understand', 'what is'],
        TaskType.TRANSFORMATION: ['convert', 'transform', 'refactor', 'migrate', 'change'],
        TaskType.QA: ['why', 'how', 'what', 'when', 'where', 'who', '?'],
        TaskType.REASONING: ['think', 'reason', 'deduce', 'infer', 'conclude', 'compare'],
        TaskType.CODE: ['implement', 'code', 'function', 'class', 'fix bug', 'debug'],
    }
    
    def detect_domain(self, features: TaskFeatures, prompt: str) -> tuple[Domain, float]:
        """
        Detect the domain of a task.
        
        Args:
            features: Extracted task features
            prompt: Original prompt text
            
        Returns:
            Tuple of (domain, confidence score)
        """
        prompt_lower = prompt.lower()
        scores = {}
        
        for domain, keywords in self.DOMAIN_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in prompt_lower)
            scores[domain] = score
        
        # Factor in code presence
        if features.has_code:
            scores[Domain.SOFTWARE] = scores.get(Domain.SOFTWARE, 0) + 3
        
        # Find best match
        best_domain = max(scores, key=scores.get) if scores else Domain.GENERAL
        max_score = scores.get(best_domain, 0)
        
        # Calculate confidence
        total_score = sum(scores.values()) or 1
        confidence = max_score / total_score if total_score > 0 else 0.5
        
        # Default to GENERAL if low confidence
        if max_score < 2:
            return Domain.GENERAL, 0.5
        
        return best_domain, min(confidence, 1.0)
    
    def detect_task_type(self, prompt: str, features: TaskFeatures) -> tuple[TaskType, float]:
        """
        Detect the type of task.
        
        Args:
            prompt: Original prompt text
            features: Extracted task features
            
        Returns:
            Tuple of (task type, confidence score)
        """
        prompt_lower = prompt.lower()
        scores = {}
        
        for task_type, indicators in self.TASK_TYPE_INDICATORS.items():
            score = sum(1 for ind in indicators if ind in prompt_lower)
            scores[task_type] = score
        
        # Boost CODE type if code is present
        if features.has_code:
            scores[TaskType.CODE] = scores.get(TaskType.CODE, 0) + 2
        
        # Boost QA if questions detected
        if features.has_questions:
            scores[TaskType.QA] = scores.get(TaskType.QA, 0) + 1
        
        # Find best match
        best_type = max(scores, key=scores.get) if scores else TaskType.GENERATION
        max_score = scores.get(best_type, 0)
        
        # Calculate confidence
        total_score = sum(scores.values()) or 1
        confidence = max_score / total_score if total_score > 0 else 0.5
        
        return best_type, min(confidence, 1.0)
