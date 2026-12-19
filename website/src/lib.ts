export const base = import.meta.env.BASE_URL.replace(/\/?$/, "/");
export const owner = "https://github.com/wu-jintao";
export const repo = owner + "/MiniMax-H3-Ascend-Optimization";
export const pr = "https://github.com/vllm-project/vllm-omni/pull/12464";
export const proof = "c19119abd00e26bb20ae56e9b363f517af2451a6";
export const evidence = owner + "/vllm-omni/tree/" + proof;
export const contest = "https://competition.gitcode.com/competition/2128344276733841409/intro";
export const translate = (zh: boolean) => (en: string, cn: string) => (zh ? cn : en);
