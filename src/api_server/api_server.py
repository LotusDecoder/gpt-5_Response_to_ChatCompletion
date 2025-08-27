from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from openai import OpenAI
from dotenv import load_dotenv
import os
import time
import json
import asyncio
import concurrent.futures
from fastapi.responses import StreamingResponse

# 加载环境变量
load_dotenv()

# 获取API密钥
openai_api_key = os.getenv('OPENAI_API_KEY')
auth_key = os.getenv('auth_key')  # 添加用于验证的密钥

if not openai_api_key:
    raise ValueError("未找到 OPENAI_API_KEY 环境变量，请确保在 .env 文件中设置")
if not auth_key:
    raise ValueError("未找到 auth_key 环境变量，请确保在 .env 文件中设置")

# 初始化安全验证
security = HTTPBearer()

# 验证函数
async def verify_api_key(credentials: HTTPAuthorizationCredentials = Depends(security)):
    if credentials.credentials != auth_key:
        raise HTTPException(
            status_code=401,
            detail="无效的API密钥",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return credentials.credentials

# 初始化OpenAI客户端
openai_client = OpenAI(api_key=openai_api_key)

# 创建FastAPI应用
app = FastAPI(title="OpenAI 兼容API")

class Message(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Message]
    temperature: Optional[float] = 0.5
    top_p: Optional[float] = 1.0
    max_tokens: Optional[int] = None
    presence_penalty: Optional[float] = 0
    frequency_penalty: Optional[float] = 0
    stream: Optional[bool] = False

class Choice(BaseModel):
    index: int
    message: Message
    finish_reason: str

class ChatCompletionResponse(BaseModel):
    id: str
    object: str
    created: int
    model: str
    choices: List[Choice]
    usage: Dict[str, int]

# 添加模型映射字典
OPENAI_MODEL_MAPPING = {
    "gpt-5": "gpt-5",
    "o4-mini": "o4-mini"
}

class Model(BaseModel):
    id: str
    object: str
    created: int
    owned_by: str

class ModelsResponse(BaseModel):
    object: str
    data: List[Model]

@app.get("/v1/models", response_model=ModelsResponse)
async def list_models():
    """返回可用的模型列表"""
    models = []
    for model_id in OPENAI_MODEL_MAPPING.keys():
        models.append(Model(
            id=model_id,
            object="model",
            created=int(time.time()),
            owned_by="openai"
        ))
    
    return ModelsResponse(
        object="list",
        data=models
    )

@app.get("/models")
async def list_models_alt():
    """OpenWebUI 有时会访问这个简化路径"""
    return await list_models()

@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def create_chat_completion(
    request: ChatCompletionRequest,
    api_key: str = Depends(verify_api_key)
):
    try:
        # 验证并转换模型名称
        openai_model = OPENAI_MODEL_MAPPING.get(request.model.lower())
        if not openai_model:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的模型: {request.model}. 支持的模型: {', '.join(OPENAI_MODEL_MAPPING.keys())}"
            )

        # 根据模型选择不同的消息格式处理方式
        if openai_model == "gpt-5":
            # GPT-5 使用 Responses API - 转换消息格式并提取用户输入
            user_input = ""
            system_instruction = ""
            
            # 从消息中提取系统指令和用户输入
            for msg in request.messages:
                if msg.role == "system":
                    system_instruction = msg.content
                elif msg.role == "user":
                    user_input += msg.content + " "
                elif msg.role == "assistant":
                    # 对于多轮对话，可以在这里处理助手消息
                    user_input += f"Assistant said: {msg.content} "
            
            if not user_input.strip():
                raise HTTPException(status_code=400, detail="No user input found")
            
            # 如果请求流式响应，使用异步处理防止超时
            if request.stream:
                async def generate_gpt5_stream():
                    response_id = f"chatcmpl-{os.urandom(4).hex()}"
                    
                    # 使用线程池执行器运行同步的OpenAI API调用
                    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                    loop = asyncio.get_event_loop()
                    
                    # 创建Future来运行同步API调用
                    future = loop.run_in_executor(
                        executor,
                        lambda: openai_client.responses.create(
                            model=openai_model,
                            instructions=system_instruction,
                            input=user_input.strip(),
                            reasoning={"effort": "high"},
                            text={"verbosity": "high"}
                        )
                    )
                    
                    # 方案1：使用空chunks作为心跳（不发送可见内容）
                    # 发送空的初始chunk以启动流
                    initial_chunk = {
                        "id": response_id,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": request.model,
                        "choices": [{
                            "index": 0,
                            "delta": {},  # 空delta，不添加任何内容
                            "finish_reason": None
                        }]
                    }
                    yield f"data: {json.dumps(initial_chunk, ensure_ascii=False)}\n\n"
                    
                    # 等待API响应，同时定期发送空心跳
                    heartbeat_interval = 5  # 每5秒发送一个心跳
                    
                    while not future.done():
                        try:
                            # 等待一小段时间
                            await asyncio.wait_for(
                                asyncio.shield(future),
                                timeout=heartbeat_interval
                            )
                        except asyncio.TimeoutError:
                            # 发送空心跳chunk以保持连接活跃
                            # 注意：这里发送空的delta，不会添加到消息内容
                            heartbeat_chunk = {
                                "id": response_id,
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": request.model,
                                "choices": [{
                                    "index": 0,
                                    "delta": {},  # 空delta
                                    "finish_reason": None
                                }]
                            }
                            yield f"data: {json.dumps(heartbeat_chunk, ensure_ascii=False)}\n\n"
                    
                    # 获取响应
                    try:
                        response = await future
                    except Exception as e:
                        # 如果API调用失败，发送错误消息
                        error_chunk = {
                            "id": response_id,
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": request.model,
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "content": f"Error: {str(e)}"
                                },
                                "finish_reason": "stop"
                            }]
                        }
                        yield f"data: {json.dumps(error_chunk, ensure_ascii=False)}\n\n"
                        yield "data: [DONE]\n\n"
                        return
                    
                    # 提取助手回复内容
                    if hasattr(response, 'output_text') and response.output_text:
                        assistant_content = response.output_text
                    elif hasattr(response, 'output') and response.output:
                        assistant_content = ""
                        for item in response.output:
                            if hasattr(item, 'content') and item.content:
                                for content_item in item.content:
                                    if hasattr(content_item, 'text') and content_item.text:
                                        assistant_content += content_item.text
                    else:
                        assistant_content = str(response)
                    
                    # 直接流式发送实际内容（没有thinking消息）
                    chunks = []
                    current_chunk = ""
                    
                    for char in assistant_content:
                        current_chunk += char
                        if char in [' ', '\n', '.', ',', '!', '?', ';', ':'] or len(current_chunk) >= 10:
                            if current_chunk:
                                chunks.append(current_chunk)
                                current_chunk = ""
                    
                    if current_chunk:
                        chunks.append(current_chunk)
                    
                    for chunk in chunks:
                        chunk_data = {
                            "id": response_id,
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": request.model,
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "content": chunk
                                },
                                "finish_reason": None
                            }]
                        }
                        yield f"data: {json.dumps(chunk_data, ensure_ascii=False)}\n\n"
                        await asyncio.sleep(0.01)
                    
                    # 发送完成标记
                    final_chunk = {
                        "id": response_id,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": request.model,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": "stop"
                        }]
                    }
                    yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"
                    yield "data: [DONE]\n\n"

                return StreamingResponse(
                    generate_gpt5_stream(),
                    media_type="text/event-stream"
                )
            else:
                # 非流式响应：使用同步方式
                response = openai_client.responses.create(
                    model=openai_model,
                    instructions=system_instruction,
                    input=user_input.strip(),
                    reasoning={"effort": "high"},
                    text={"verbosity": "high"}
                )
                
                # 提取助手回复内容
                if hasattr(response, 'output_text') and response.output_text:
                    assistant_content = response.output_text
                elif hasattr(response, 'output') and response.output:
                    assistant_content = ""
                    for item in response.output:
                        if hasattr(item, 'content') and item.content:
                            for content_item in item.content:
                                if hasattr(content_item, 'text') and content_item.text:
                                    assistant_content += content_item.text
                else:
                    assistant_content = str(response)
        else:
            # 其他模型使用传统的 chat completions API
            # 构建 OpenAI 消息格式
            openai_messages = []
            
            # 处理所有消息，保持原始格式
            for msg in request.messages:
                openai_messages.append({
                    "role": msg.role,
                    "content": msg.content
                })
            
            # 如果消息列表为空，抛出错误
            if not openai_messages:
                raise HTTPException(status_code=400, detail="No messages found")
            
            # 使用传统的 chat completions API
            response = openai_client.chat.completions.create(
                model=openai_model,
                messages=openai_messages,
                temperature=request.temperature,
                top_p=request.top_p,
                max_tokens=request.max_tokens,
                presence_penalty=request.presence_penalty,
                frequency_penalty=request.frequency_penalty,
                stream=request.stream
            )
            
            if request.stream:
                # 处理流式响应
                async def generate_stream():
                    response_id = f"chatcmpl-{os.urandom(4).hex()}"
                    
                    for chunk in response:
                        if chunk.choices[0].delta.content:
                            chunk_data = {
                                "id": response_id,
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": request.model,
                                "choices": [{
                                    "index": 0,
                                    "delta": {
                                        "content": chunk.choices[0].delta.content
                                    },
                                    "finish_reason": chunk.choices[0].finish_reason
                                }]
                            }
                            yield f"data: {json.dumps(chunk_data, ensure_ascii=False)}\n\n"
                            
                    yield "data: [DONE]\n\n"

                return StreamingResponse(
                    generate_stream(),
                    media_type="text/event-stream"
                )
            
            assistant_content = response.choices[0].message.content
        
        print(f"OpenAI Response: {assistant_content}")

        # 如果不是流式请求，返回完整响应
        if not request.stream:
            return ChatCompletionResponse(
                id=f"chatcmpl-{os.urandom(4).hex()}",
                object="chat.completion",
                created=int(time.time()),
                model=request.model,
                choices=[
                    Choice(
                        index=0,
                        message=Message(role="assistant", content=assistant_content),
                        finish_reason="stop"
                    )
                ],
                usage={
                    "prompt_tokens": getattr(response.usage, 'prompt_tokens', 0) if hasattr(response, 'usage') and response.usage else 0,
                    "completion_tokens": getattr(response.usage, 'completion_tokens', 0) if hasattr(response, 'usage') and response.usage else 0,
                    "total_tokens": getattr(response.usage, 'total_tokens', 0) if hasattr(response, 'usage') and response.usage else 0
                } if openai_model != "gpt-5" else {
                    "prompt_tokens": getattr(response.usage, 'input_tokens', 0) if hasattr(response, 'usage') and response.usage else 0,
                    "completion_tokens": getattr(response.usage, 'output_tokens', 0) if hasattr(response, 'usage') and response.usage else 0,
                    "total_tokens": getattr(response.usage, 'total_tokens', 0) if hasattr(response, 'usage') and response.usage else 0
                }
            )
        
        # 流式响应已在上面处理，这里不会到达
        pass

    except HTTPException as he:
        # Re-raise HTTP exceptions (like the streaming not supported error)
        print(f"HTTPException: {he.detail}")
        raise he
    except Exception as e:
        import traceback
        print(f"Error processing request: {str(e)}")
        print(f"Model: {request.model}, OpenAI Model: {openai_model if 'openai_model' in locals() else 'unknown'}")
        print(f"Exception type: {type(e).__name__}")
        print(f"Traceback: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=8000,
        timeout_keep_alive=3600,  # 保持连接超时时间
        log_level="info",
        # 如果使用 gunicorn 作为 worker，还需要设置 worker_class="uvicorn.workers.UvicornWorker"
    )