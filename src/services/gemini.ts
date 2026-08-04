import { GoogleGenAI, Type } from "@google/genai";
import { Task, Evaluation, RubricItem } from "../types";

export interface ProcessedFile {
  name: string;
  type: 'pdf' | 'text';
  data: string; // base64 for pdf, raw text for text
}

export async function generateRubric(description: string): Promise<Omit<RubricItem, 'id'>[]> {
  const customKey = localStorage.getItem("CUSTOM_GEMINI_API_KEY");
  const apiKey = customKey || process.env.GEMINI_API_KEY;
  if (!apiKey) throw new Error("API Key is missing");
  
  const ai = new GoogleGenAI({ apiKey });
  const systemInstruction = "당신은 교육 평가 전문가입니다. 주어진 과제 설명을 바탕으로 평가 루브릭(채점 기준표)을 3~5개 항목으로 생성하세요. 각 항목의 만점(maxScore)의 합은 100점이 되도록 하거나 적절히 배분하세요.";
  
  const response = await ai.models.generateContent({
    model: "gemini-3.5-flash-lite",
    contents: `[과제 설명]:\n${description}`,
    config: {
      systemInstruction,
      responseMimeType: "application/json",
      responseSchema: {
        type: Type.ARRAY,
        items: {
          type: Type.OBJECT,
          properties: {
            name: { type: Type.STRING, description: "평가 항목 이름 (예: 창의성, 논리성)" },
            description: { type: Type.STRING, description: "평가 항목에 대한 상세 설명 및 채점 기준" },
            maxScore: { type: Type.NUMBER, description: "이 항목의 만점" }
          },
          required: ["name", "description", "maxScore"]
        }
      }
    }
  });

  const text = response.text;
  if (!text) throw new Error("No response from Gemini API");

  return JSON.parse(text);
}

export async function evaluateBulkAnswers(
  task: Task,
  files: ProcessedFile[]
): Promise<Omit<Evaluation, 'id' | 'taskId' | 'createdAt'>[]> {
  const customKey = localStorage.getItem("CUSTOM_GEMINI_API_KEY");
  const apiKey = customKey || process.env.GEMINI_API_KEY;
  if (!apiKey) throw new Error("API Key is missing");

  const ai = new GoogleGenAI({ apiKey });

  const rubricText = task.rubric
    .map((r) => `- [ID: ${r.id}] ${r.name} (Max Score: ${r.maxScore}): ${r.description}`)
    .join("\n");

  const systemInstruction = `
[역할]: 당신은 엄격하고 공정한 전문 교사입니다.
[작업]:
1. 입력된 여러 학생의 답안 파일(텍스트 또는 PDF) 내용에서 각 학생의 학번(있는 경우)과 이름, 서술형 답안을 추출하세요 (최대 30명).
2. 제공된 채점 기준표(Rubric)에 따라 각 학생의 답안을 엄정하게 채점하세요.
3. 만점에서 감점된 경우, 각 루브릭 영역별로 [어떤 영역에서 몇 점 감점되었는지]와 [그 구체적인 이유]를 교사와 학습자 모두가 직관적으로 이해할 수 있도록 핵심 단어 및 간결한 사유(예: "핵심 개념 누락", "논리 전개 비약", "독창성 부족", "근거 제시 미흡")로 'reasoning'에 반드시 명시하세요.
4. 모든 학생들의 답안을 서로 비교하여 표절율(0~100%)을 계산하세요.
5. 각 학생별로 채점 결과, 영역별 감점 사유, 표절율, 그리고 종합 피드백(영역별 감점 요약 포함)을 JSON 배열로 반환하세요.
`;

  let promptText = `
[문제 설명]:
${task.description}

[채점 기준표]:
${rubricText}
`;

  const samples = task.perfectSamples || ((task as any).perfectSample ? [(task as any).perfectSample] : []);

  if (samples.length > 0) {
    promptText += `
[만점 샘플 (참고용)]:
아래는 이 과제의 만점에 가까운 예시 답안들입니다. 채점 시 이 샘플들의 수준과 방향성을 기준으로 삼아 채점의 정확도와 신뢰도를 높이세요.
`;
  }

  promptText += `
[학생들의 답안 파일 모음]:
아래에 각 학생의 파일 내용이 제공됩니다. 파일명이나 내용에서 학생의 학번과 이름을 유추하거나 추출하세요.
`;

  const parts: any[] = [{ text: promptText }];

  if (samples.length > 0) {
    samples.forEach((sample, index) => {
      parts.push({ text: `\n--- 만점 샘플 ${index + 1} 시작: ${sample.name} ---\n` });
      if (sample.type === 'pdf') {
        parts.push({
          inlineData: {
            mimeType: 'application/pdf',
            data: sample.data
          }
        });
      } else {
        parts.push({ text: sample.data });
      }
      parts.push({ text: `\n--- 만점 샘플 ${index + 1} 끝 ---\n` });
    });
  }

  for (const file of files) {
    parts.push({ text: `\n--- 파일 시작: ${file.name} ---\n` });
    if (file.type === 'pdf') {
      parts.push({
        inlineData: {
          mimeType: 'application/pdf',
          data: file.data
        }
      });
    } else {
      parts.push({ text: file.data });
    }
    parts.push({ text: `\n--- 파일 끝: ${file.name} ---\n` });
  }

  const response = await ai.models.generateContent({
    model: "gemini-3.5-flash-lite",
    contents: { parts },
    config: {
      systemInstruction,
      responseMimeType: "application/json",
      responseSchema: {
        type: Type.ARRAY,
        description: "학생별 채점 결과 목록",
        items: {
          type: Type.OBJECT,
          properties: {
            studentId: { type: Type.STRING, description: "학생의 학번 (찾을 수 없는 경우 빈 문자열)" },
            studentName: { type: Type.STRING, description: "학생 이름" },
            answer: { type: Type.STRING, description: "추출된 학생의 답안 원문 요약 또는 전체" },
            scores: {
              type: Type.ARRAY,
              description: "각 채점 기준 항목별 점수 및 이유",
              items: {
                type: Type.OBJECT,
                properties: {
                  rubricItemId: { type: Type.STRING, description: "채점 기준 항목의 ID" },
                  score: { type: Type.NUMBER, description: "부여된 점수" },
                  reasoning: { type: Type.STRING, description: "루브릭 영역별 감점 사유 (직관적이고 핵심적인 단어로 감점 원인 및 이유 명시, 예: '핵심 개념 누락', '논리 전개 비약')" },
                },
                required: ["rubricItemId", "score", "reasoning"],
              },
            },
            totalScore: { type: Type.NUMBER, description: "총합 점수" },
            plagiarismRate: { type: Type.NUMBER, description: "표절율 (0~100)" },
            feedback: { type: Type.STRING, description: "영역별 감점 요약 및 개선점 종합 피드백" },
          },
          required: ["studentName", "answer", "scores", "totalScore", "plagiarismRate", "feedback"],
        },
      },
    },
  });

  const text = response.text;
  if (!text) throw new Error("No response from Gemini API");

  return JSON.parse(text);
}
