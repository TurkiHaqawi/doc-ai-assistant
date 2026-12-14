# Development image for the DocAI frontend (Vite dev server with HMR).
FROM node:24.23.0-alpine

WORKDIR /app

# Layer caching: install dependencies before copying source.
# `npm ci` installs exactly what package-lock.json says (reproducible).
# It also builds Linux-native binaries (esbuild/rollup/tailwind) - which is why
# the host's macOS node_modules must never be mounted over /app/node_modules.
COPY package.json package-lock.json ./
RUN npm ci

COPY . .

EXPOSE 5173
CMD ["npm", "run", "dev"]
