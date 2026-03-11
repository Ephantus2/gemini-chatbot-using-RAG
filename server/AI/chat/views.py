from google import genai
from django.conf import settings
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status

from .rag_engine import search_documents

client = genai.Client(
    api_key=settings.GEMINI_API_KEY
)

class ChatbotAPIView(APIView):
    def post(self, request):
        message = request.data.get("message")
        if not message:
            return Response(
 {"error": "Message is required"},
 status=status.HTTP_400_BAD_REQUEST
)
        history = request.session.get("chat_history", [])
        history.append({
 "role": "user",
 "content": message
})
        conversation = ""
        
        for msg in history:
            if msg["role"] == "user":
                conversation += f"Student: {msg['content']}\n"
            else:
                conversation += f"Assistant: {msg['content']}\n"
        
        relevant_docs = search_documents(message)
        context = "\n".join(relevant_docs)
        prompt = f"""
You are a university assistant chatbot.

Answer ONLY using the university information below.

If the question is unrelated say:
"I can only answer questions about this university."

Relevant Information:
{context}

Conversation History:
{conversation}

Student Question:
{message}
"""
        response = client.models.generate_content(
         model="gemini-3-flash-preview",
         contents=prompt
        )
        reply = response.text
        history.append({
 "role": "assistant",
 "content": reply
})
        history = history[-10:]
        request.session["chat_history"] = history
        return Response({
 "reply": reply
})