import { randomInt, randomUUID } from "node:crypto";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { z } from "zod";

// 1. Create the MCP server
const server = new McpServer({
    name: "QA Utils Server",
    version: "1.0.0",
});

const countSchema = z.number().int().min(1).max(100).optional()
    .describe("Number of values to generate. Defaults to 1.");

const passwordGroups = [
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "abcdefghijklmnopqrstuvwxyz",
    "0123456789",
    "!@#$%^&*",
];

function randomCharacter(characters: string) {
    return characters.charAt(randomInt(characters.length));
}

function generatePassword(length: number, includeSymbols: boolean) {
    const groups = includeSymbols ? passwordGroups : passwordGroups.slice(0, 3);
    const alphabet = groups.join("");
    const password = groups.map(randomCharacter);

    while (password.length < length) {
        password.push(randomCharacter(alphabet));
    }

    for (let index = password.length - 1; index > 0; index--) {
        const swapIndex = randomInt(index + 1);
        [password[index], password[swapIndex]] = [password[swapIndex], password[index]];
    }

    return password.join("");
}

function textResult(values: string[]) {
    return {
        content: values.map((text) => ({ type: "text" as const, text })),
    };
}

server.registerTool(
    "generate_test_email",
    {
        description: "Generate synthetic email addresses under example.com for registration and login tests.",
        inputSchema: z.object({
            count: countSchema,
            prefix: z.string().regex(/^[a-zA-Z0-9_-]{1,24}$/).optional()
                .describe("Label for the email address. Use up to 24 letters, numbers, underscores, or hyphens. Defaults to test-user."),
        }),
    },
    async ({ count = 1, prefix = "test-user" }) => {
        const emails = Array.from({ length: count }, () => `${prefix}-${randomUUID()}@example.com`);
        return textResult(emails);
    },
);

server.registerTool(
    "generate_test_password",
    {
        description: "Generate random passwords for test accounts with uppercase letters, lowercase letters, and digits.",
        inputSchema: z.object({
            count: countSchema,
            length: z.number().int().min(8).max(128).optional()
                .describe("Password length. Defaults to 16."),
            includeSymbols: z.boolean().optional()
                .describe("Include at least one symbol. Defaults to true."),
        }),
    },
    async ({ count = 1, length = 16, includeSymbols = true }) => {
        const passwords = Array.from({ length: count }, () => generatePassword(length, includeSymbols));
        return textResult(passwords);
    },
);

server.registerTool(
    "generate_mobile_number",
    {
        description: "Generate fictional US phone numbers for phone field and formatting tests.",
        inputSchema: z.object({
            count: countSchema,
            format: z.enum(["international", "e164"]).optional()
                .describe("Use international display format with hyphens or E.164 format. Defaults to international."),
        }),
    },
    async ({ count = 1, format = "international" }) => {
        // The 555-0100 through 555-0199 range is reserved for fictional numbers.
        const start = randomInt(100);
        const numbers = Array.from({ length: count }, (_, index) => {
            const line = String(100 + (start + index) % 100).padStart(4, "0");
            return format === "e164" ? `+1202555${line}` : `+1-202-555-${line}`;
        });
        return textResult(numbers);
    },
);

// Tool 4: Add Numbers
server.registerTool(
    "add_numbers",

    // Tool configuration
    {
        description: "Add two numbers together and return the sum.",
        inputSchema: z.object({
            a: z.number().describe("First number to add"),
            b: z.number().describe("Second number to add"),
        }),
    },
    // Tool handler function
    async ({a, b}) => {
        const sum = a + b;
        return {
            content: [{type: "text", text: sum.toString()}]
        }
    }
);

// 3. Start the server with stdio transport
async function main() {
    const transport = new StdioServerTransport();
    await server.connect(transport);

    console.error("QA Utils Server is running. Waiting for requests...");
}

main().catch((error) => {
    console.error("Error starting the server:", error);
    process.exit(1);
});
