"""
Agente VLM usando Gemma 3 com framework Agno
"""

import base64
import io
import logging
from typing import Optional, Union, Any, Dict
from pathlib import Path

import ollama
from PIL import Image
from pydantic import BaseModel
from agno.agent import Agent

from config.vlm_config import AgentConfig, DEFAULT_CONFIG


class VLMResponse(BaseModel):
    """Resposta do agente VLM"""
    text: str
    confidence: Optional[float] = None
    metadata: Dict[str, Any] = {}


class VLMGemma3Agent(Agent):
    """
    Agente VLM usando modelo Gemma 3 através do Ollama
    Capaz de processar texto e imagens
    """
    
    def __init__(self, config: Optional[AgentConfig] = None):
        """
        Inicializa o agente VLM
        
        Args:
            config: Configuração do agente (usa padrão se None)
        """
        self.config = config or DEFAULT_CONFIG
        
        # Inicializar o Agent base do Agno
        super().__init__(
            name=self.config.name,
            description=self.config.description
        )
        
        # Setup logging
        logging.basicConfig(level=getattr(logging, self.config.log_level))
        self.logger = logging.getLogger(__name__)
        
        # Inicializar cliente Ollama
        self.client = ollama.Client(host=self.config.vlm_config.base_url)
        
        # Verificar se o modelo está disponível
        self._check_model_availability()
    
    def _check_model_availability(self) -> None:
        """Verifica se o modelo Gemma 3 está disponível no Ollama"""
        try:
            models_response = self.client.list()
            available_models = []
            
            # Verificar se há modelos disponíveis
            if 'models' in models_response and models_response['models']:
                available_models = [model.get('name', '') for model in models_response['models']]
            
            self.logger.info(f"Modelos disponíveis: {available_models}")
            
            if self.config.vlm_config.model_name not in available_models:
                self.logger.warning(
                    f"Modelo {self.config.vlm_config.model_name} não encontrado. "
                    f"Tentando baixar..."
                )
                # Tentar baixar o modelo
                self.client.pull(self.config.vlm_config.model_name)
                self.logger.info(f"Modelo {self.config.vlm_config.model_name} baixado com sucesso!")
            else:
                self.logger.info(f"Modelo {self.config.vlm_config.model_name} está disponível!")
            
        except Exception as e:
            self.logger.error(f"Erro ao verificar disponibilidade do modelo: {e}")
            self.logger.info("Continuando sem verificação de modelo...")
            # Não falhar a inicialização, apenas logar o aviso
    
    def _encode_image(self, image_path: Union[str, Path]) -> str:
        """
        Codifica uma imagem em base64
        
        Args:
            image_path: Caminho para a imagem
            
        Returns:
            String base64 da imagem
        """
        try:
            image_path = Path(image_path)
            if not image_path.exists():
                raise FileNotFoundError(f"Imagem não encontrada: {image_path}")
            
            # Verificar formato suportado
            if image_path.suffix.lower().lstrip('.') not in self.config.vlm_config.supported_formats:
                raise ValueError(f"Formato não suportado: {image_path.suffix}")
            
            # Carregar e redimensionar imagem se necessário
            with Image.open(image_path) as img:
                # Redimensionar se maior que o máximo permitido
                max_size = self.config.vlm_config.max_image_size
                if max(img.size) > max_size:
                    img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
                
                # Converter para RGB se necessário
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Salvar em buffer
                buffer = io.BytesIO()
                img.save(buffer, format='JPEG', quality=85)
                
                # Codificar em base64
                return base64.b64encode(buffer.getvalue()).decode('utf-8')
                
        except Exception as e:
            self.logger.error(f"Erro ao codificar imagem: {e}")
            raise
    
    async def process_text(self, text: str) -> VLMResponse:
        """
        Processa apenas texto
        
        Args:
            text: Texto para processar
            
        Returns:
            Resposta do modelo
        """
        try:
            response = self.client.chat(
                model=self.config.vlm_config.model_name,
                messages=[
                    {
                        'role': 'system',
                        'content': self.config.system_prompt
                    },
                    {
                        'role': 'user',
                        'content': text
                    }
                ],
                options={
                    'temperature': self.config.vlm_config.temperature,
                    'num_predict': self.config.vlm_config.max_tokens,
                }
            )
            
            return VLMResponse(
                text=response['message']['content'],
                metadata={
                    'model': self.config.vlm_config.model_name,
                    'type': 'text_only'
                }
            )
            
        except Exception as e:
            self.logger.error(f"Erro ao processar texto: {e}")
            raise
    
    async def process_image_with_text(
        self, 
        image_path: Union[str, Path], 
        prompt: str = "Descreva esta imagem em detalhes."
    ) -> VLMResponse:
        """
        Processa imagem com prompt de texto
        
        Args:
            image_path: Caminho para a imagem
            prompt: Prompt para análise da imagem
            
        Returns:
            Resposta do modelo
        """
        if not self.config.vlm_config.vision_enabled:
            raise ValueError("Processamento de imagens não está habilitado")
        
        try:
            # Verificar se o arquivo existe
            image_path = Path(image_path)
            if not image_path.exists():
                raise FileNotFoundError(f"Arquivo de imagem não encontrado: {image_path}")
            
            self.logger.info(f"Processando imagem: {image_path}")
            
            # Codificar imagem
            image_b64 = self._encode_image(image_path)
            self.logger.info(f"Imagem codificada, tamanho base64: {len(image_b64)} caracteres")
            
            # Verificar se o modelo suporta visão
            model_name = self.config.vlm_config.model_name
            
            # Forçar teste com o modelo especificado primeiro
            model_to_use = model_name
            self.logger.info(f"Tentando usar modelo especificado: {model_name}")
            
            # Se for gemma e falhar, fazer fallback para llava
            use_fallback = False
            if "gemma" in model_name.lower():
                self.logger.info(f"Modelo Gemma detectado: {model_name}. Tentando usar diretamente primeiro...")
                # Vamos tentar usar o Gemma primeiro, e só fazer fallback se falhar
            
            # Fazer requisição para o modelo
            messages = [
                {
                    'role': 'user',
                    'content': prompt,
                    'images': [image_b64]
                }
            ]
            
            response = self.client.chat(
                model=model_to_use,
                messages=messages,
                options={
                    'temperature': self.config.vlm_config.temperature,
                    'num_predict': self.config.vlm_config.max_tokens,
                }
            )
            
            return VLMResponse(
                text=response['message']['content'],
                metadata={
                    'model': model_to_use,
                    'type': 'vision_language',
                    'image_path': str(image_path),
                    'original_model': self.config.vlm_config.model_name
                }
            )
            
        except Exception as e:
            self.logger.error(f"Erro ao processar imagem: {e}")
            raise
    
    async def analyze_image(self, image_path: Union[str, Path]) -> VLMResponse:
        """
        Analisa uma imagem fornecendo descrição detalhada
        
        Args:
            image_path: Caminho para a imagem
            
        Returns:
            Análise detalhada da imagem
        """
        prompt = """Analise esta imagem em detalhes. Inclua:
        1. Descrição geral da cena
        2. Objetos e pessoas presentes
        3. Cores predominantes
        4. Composição e estilo
        5. Qualquer texto visível
        6. Contexto ou ambiente"""
        
        return await self.process_image_with_text(image_path, prompt)
    
    async def extract_text_from_image(self, image_path: Union[str, Path]) -> VLMResponse:
        """
        Extrai texto de uma imagem (OCR)
        
        Args:
            image_path: Caminho para a imagem
            
        Returns:
            Texto extraído da imagem
        """
        prompt = """INSTRUÇÕES PARA OCR PRECISO:

Analise cuidadosamente esta imagem e extraia TODO o texto visível com MÁXIMA PRECISÃO.

IMPORTANTE:
- Leia cada letra, número e símbolo com extremo cuidado
- Não faça suposições - leia exatamente o que está escrito
- Se uma palavra parecer abreviada ou truncada, tente identificar a palavra completa mais provável
- Preste atenção especial a:
  * Nomes de produtos (podem estar em maiúsculas)
  * Preços e valores monetários
  * Códigos e números
  * Unidades de medida (g, kg, L, ml, etc.)

FORMATO DA RESPOSTA:
Liste cada texto encontrado de forma clara e organizada.
Se houver dúvidas sobre alguma letra/palavra, mencione as alternativas possíveis.

Extraia TODO o texto visível agora:"""
        
        return await self.process_image_with_text(image_path, prompt)
    
    def run(self, message: str = "", **kwargs) -> str:
        """
        Método run do framework Agno
        
        Args:
            message: Mensagem de entrada
            **kwargs: Argumentos adicionais
            
        Returns:
            Resposta processada
        """
        try:
            # Se há uma imagem nos kwargs
            if 'image_path' in kwargs:
                return self.process_image_with_text_sync(kwargs['image_path'], message or 'Descreva esta imagem.')
            else:
                # Processamento de texto
                return self.process_text_sync(message)
                
        except Exception as e:
            self.logger.error(f"Erro no método run: {e}")
            return f"Erro ao processar: {str(e)}"
    
    def process_text_sync(self, text: str) -> str:
        """
        Versão síncrona do processamento de texto
        
        Args:
            text: Texto para processar
            
        Returns:
            Resposta processada
        """
        try:
            response = self.client.chat(
                model=self.config.vlm_config.model_name,
                messages=[
                    {
                        'role': 'system',
                        'content': self.config.system_prompt
                    },
                    {
                        'role': 'user',
                        'content': text
                    }
                ],
                options={
                    'temperature': self.config.vlm_config.temperature,
                    'num_predict': self.config.vlm_config.max_tokens,
                }
            )
            
            return response['message']['content']
            
        except Exception as e:
            self.logger.error(f"Erro ao processar texto: {e}")
            return f"Erro ao processar texto: {str(e)}"
    
    def process_image_with_text_sync(self, image_path: Union[str, Path], prompt: str = "Descreva esta imagem.") -> str:
        """
        Versão síncrona do processamento de imagem
        
        Args:
            image_path: Caminho para a imagem
            prompt: Prompt para análise da imagem
            
        Returns:
            Resposta processada
        """
        if not self.config.vlm_config.vision_enabled:
            return "Processamento de imagens não está habilitado"
        
        try:
            # Verificar se o arquivo existe
            image_path = Path(image_path)
            if not image_path.exists():
                return f"Arquivo de imagem não encontrado: {image_path}"
            
            self.logger.info(f"Processando imagem: {image_path}")
            self.logger.info(f"Tamanho do arquivo: {image_path.stat().st_size} bytes")
            
            # Codificar imagem
            image_b64 = self._encode_image(image_path)
            self.logger.info(f"Imagem codificada em base64, tamanho: {len(image_b64)} caracteres")
            
            # Verificar se o modelo suporta visão
            model_name = self.config.vlm_config.model_name
            if "gemma" in model_name.lower() and ":9b" in model_name:
                # Usar um modelo com suporte a visão
                vision_model = "llava:7b"  # Modelo conhecido por suporte a visão
                self.logger.warning(f"Tentando usar modelo de visão {vision_model} em vez de {model_name}")
                
                try:
                    # Tentar baixar o modelo de visão se não existir
                    self.client.pull(vision_model)
                    model_to_use = vision_model
                except:
                    # Se falhar, continuar com o modelo original
                    model_to_use = model_name
            else:
                model_to_use = model_name
            
            # Fazer requisição para o modelo
            messages = [
                {
                    'role': 'user',
                    'content': prompt,
                    'images': [image_b64]
                }
            ]
            
            self.logger.info(f"Enviando requisição para modelo: {model_to_use}")
            
            response = self.client.chat(
                model=model_to_use,
                messages=messages,
                options={
                    'temperature': self.config.vlm_config.temperature,
                    'num_predict': self.config.vlm_config.max_tokens,
                }
            )
            
            result = response['message']['content']
            self.logger.info(f"Resposta recebida, tamanho: {len(result)} caracteres")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Erro ao processar imagem: {e}")
            return f"Erro ao processar imagem: {str(e)}"
    
    def run_dict(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Método auxiliar para compatibilidade com versão anterior
        
        Args:
            input_data: Dados de entrada
            
        Returns:
            Dados de saída processados
        """
        import asyncio
        
        if 'image_path' in input_data:
            # Processamento de imagem
            prompt = input_data.get('prompt', 'Descreva esta imagem.')
            result = asyncio.run(
                self.process_image_with_text(input_data['image_path'], prompt)
            )
        elif 'text' in input_data:
            # Processamento de texto
            result = asyncio.run(self.process_text(input_data['text']))
        else:
            raise ValueError("Input deve conter 'text' ou 'image_path'")
        
        return {
            'response': result.text,
            'metadata': result.metadata
        }
