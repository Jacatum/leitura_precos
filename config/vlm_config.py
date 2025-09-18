"""
Configuração do agente VLM com Gemma 3
"""

from typing import Dict, Any, Optional
from pydantic import BaseModel, Field


class VLMConfig(BaseModel):
    """Configuração para o modelo VLM Gemma 3"""
    
    model_name: str = Field(default="gemma3:4b", description="Nome do modelo no Ollama")
    base_url: str = Field(default="http://localhost:11434", description="URL base do Ollama")
    temperature: float = Field(default=0.1, ge=0.0, le=2.0, description="Temperatura para geração")
    max_tokens: int = Field(default=2048, gt=0, description="Máximo de tokens na resposta")
    timeout: int = Field(default=30, gt=0, description="Timeout em segundos")
    
    # Configurações específicas para VLM
    vision_enabled: bool = Field(default=True, description="Habilitar processamento de imagens")
    max_image_size: int = Field(default=1024, description="Tamanho máximo da imagem em pixels")
    supported_formats: list[str] = Field(
        default=["jpg", "jpeg", "png", "bmp", "webp"], 
        description="Formatos de imagem suportados"
    )


class AgentConfig(BaseModel):
    """Configuração geral do agente"""
    
    name: str = Field(default="VLM-Gemma3-Agent", description="Nome do agente")
    description: str = Field(
        default="Agente VLM usando Gemma 3 para análise de texto e imagens",
        description="Descrição do agente"
    )
    vlm_config: VLMConfig = Field(default_factory=VLMConfig)
    
    # Configurações de sistema
    system_prompt: str = Field(
        default="""Você é um assistente inteligente capaz de analisar tanto texto quanto imagens. 
        Você pode responder perguntas sobre imagens, descrever seu conteúdo, extrair informações 
        e realizar análises detalhadas. Seja preciso e informativo em suas respostas.""",
        description="Prompt de sistema para o agente"
    )
    
    debug_mode: bool = Field(default=False, description="Modo debug ativado")
    log_level: str = Field(default="INFO", description="Nível de log")


# Configuração padrão
DEFAULT_CONFIG = AgentConfig()
