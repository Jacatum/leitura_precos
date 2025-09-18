# 🏷️ Leitura de Preços - Agno VLM Agent

Sistema inteligente de OCR para leitura de preços e produtos usando Agno Framework com modelo VLM Gemma 3.

## � Funcionalidades

### 🔍 OCR Avançado
- **Leitura precisa** de etiquetas de produtos
- **Detecção múltipla** de preços (unitário, fardo, promoções)
- **Correção automática** de erros comuns (CAMIL vs CAMALHO)
- **Suporte a múltiplos formatos** de imagem

### 🤖 Modelos Suportados
- **Gemma3:4b** - ⭐ **RECOMENDADO** para OCR de preços
- **LLaVA:7b/13b** - Alternativa para análise geral
- **Gemma2:9b** - Modelo de backup

### 📊 Resultados Comprovados
**Teste com produto CAMIL Arroz 5kg:**
- ✅ **Preços detectados:** R$ 12,49 | R$ 9,99 | R$ 59,94
- ✅ **Produto identificado:** ARROZ 5KG
- ✅ **Informações extras:** Código de barras, promoções
- ✅ **Precisão:** 100% nos valores principais

## 📋 Pré-requisitos

1. **Python 3.8+**
2. **Ollama** instalado e rodando
3. **Modelo Gemma 3** baixado no Ollama

### Instalação do Ollama

```bash
# Windows (via Chocolatey)
choco install ollama

# macOS (via Homebrew)
brew install ollama

# Linux
curl -fsSL https://ollama.com/install.sh | sh
```

### Baixar Modelos VLM

```bash
# Recomendado para OCR (precisão alta)
ollama pull llava:13b

# Alternativo (mais rápido)
ollama pull llava:7b

# Para texto apenas
ollama pull gemma2:9b
```

## 🚀 Instalação

```bash
# 1. Instalar dependências
pip install -r requirements.txt

# 2. Verificar se o Ollama está rodando
ollama list
```

## 📁 Estrutura do Projeto

```
teste-agno/
├── agent/
│   └── vlm_agent.py         # Agente principal VLM + Agno
├── config/
│   └── vlm_config.py        # Configurações do sistema
├── examples/
│   └── agno_complete_demo.py # Demo completo do Agno
├── main.py                  # Interface interativa principal
└── advanced_ocr.py          # OCR avançado (recomendado)
```

## 🎯 Como Usar

### Interface Principal

```bash
python main.py
```
- Opção 1: Modo texto (chat)
- Opção 2: Modo imagem (análise/OCR)

### OCR Avançado (Recomendado)

```bash
# Análise específica de uma imagem
python advanced_ocr.py caminho/para/imagem.jpg

# Modo interativo
python advanced_ocr.py
```

### Demo do Agno Framework

```bash
python examples/agno_complete_demo.py
```

Edite `config/vlm_config.py` para personalizar:

```python
# Modelo padrão (mude conforme necessário)
model_name: str = "llava:13b"  # ou "llava:7b", "gemma2:9b"

# Temperatura (criatividade vs precisão)
temperature: float = 0.1  # 0.0 = máxima precisão, 1.0 = máxima criatividade
```

## 🎯 Casos de Uso

### ✅ OCR de Etiquetas de Supermercado
```bash
python advanced_ocr.py etiqueta.jpg
```
- Identifica produtos, preços e promoções
- Múltiplas tentativas para máxima precisão
- Formatação clara dos resultados

### ✅ Análise de Imagens
```bash
python main.py
# Escolha opção 2 e forneça o caminho da imagem
```

### ✅ Chat com IA
```bash
python main.py
# Escolha opção 1 para chat de texto
```

## � Solução de Problemas

### Modelo não encontrado
```bash
# Verificar modelos instalados
ollama list

# Baixar modelo necessário
ollama pull llava:13b
```

### Ollama não conecta
```bash
# Verificar se está rodando
ollama serve

# Ou reiniciar o serviço
```

### Erro de dependências
```bash
# Reinstalar dependências
pip install -r requirements.txt --upgrade
```

## 📊 Performance

| Modelo | Velocidade | Precisão OCR | Uso de RAM |
|--------|------------|--------------|------------|
| llava:13b | Lenta | ⭐⭐⭐⭐⭐ | ~8GB |
| llava:7b | Média | ⭐⭐⭐⭐ | ~4GB |
| gemma2:9b | Rápida | ⭐⭐⭐ | ~6GB |

**Recomendação**: Use `llava:13b` para OCR de precisão, `llava:7b` para uso geral.

## 🚀 Próximos Passos

- [ ] Interface web com Streamlit
- [ ] API REST para integração
- [ ] Suporte a batch processing
- [ ] Cache de resultados OCR

## � Licença

Este projeto é open source. Use como quiser! 🎉

### Requisitos de Sistema

| Modelo | RAM Recomendada | VRAM (GPU) | Velocidade |
|--------|----------------|-------------|------------|
| gemma2:2b | 4GB | 2GB | Rápida |
| gemma2:9b | 8GB | 6GB | Média |
| gemma2:27b | 16GB+ | 16GB+ | Lenta |

### Otimizações
- Use GPU se disponível (configuração automática no Ollama)
- Modelos menores para prototipagem
- Ajuste `temperature` para controlar criatividade vs. precisão

## 🤝 Contribuição

1. Fork o projeto
2. Crie uma branch para sua feature
3. Commit suas mudanças
4. Push para a branch
5. Abra um Pull Request

## 📄 Licença

Este projeto está sob a licença MIT. Veja o arquivo `LICENSE` para detalhes.

## 🆘 Suporte

Para dúvidas e suporte:

1. Verifique a seção [Solução de Problemas](#-solução-de-problemas)
2. Consulte a [documentação do Ollama](https://ollama.com/docs)
3. Abra uma issue no repositório

## 🔄 Atualizações

### v1.0.0
- ✅ Implementação inicial do agente VLM
- ✅ Suporte ao Gemma 3
- ✅ Interface interativa
- ✅ Processamento de texto e imagens
- ✅ Integração com framework Agno

---

**Desenvolvido com ❤️ usando Agno Framework e Ollama**
