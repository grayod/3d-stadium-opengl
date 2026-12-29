"""Shader compilation, linking, and a small uniform interface."""

import numpy as np
import OpenGL.GL as gl


def read_shader_file(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def inject_after_version(source, snippet):
    """GLSL requires #version on line 1, so shared code goes right after it."""
    first, rest = source.split("\n", 1)
    return first + "\n\n" + snippet + "\n" + rest


def compile_shader(source, stage):
    shader = gl.glCreateShader(stage)
    gl.glShaderSource(shader, source)
    gl.glCompileShader(shader)
    if gl.glGetShaderiv(shader, gl.GL_COMPILE_STATUS) != gl.GL_TRUE:
        log = gl.glGetShaderInfoLog(shader).decode()
        gl.glDeleteShader(shader)
        raise RuntimeError(f"shader compile failed:\n{log}")
    return shader


def link_program(vertex_source, fragment_source):
    vertex = compile_shader(vertex_source, gl.GL_VERTEX_SHADER)
    fragment = compile_shader(fragment_source, gl.GL_FRAGMENT_SHADER)

    program = gl.glCreateProgram()
    gl.glAttachShader(program, vertex)
    gl.glAttachShader(program, fragment)
    gl.glLinkProgram(program)

    if gl.glGetProgramiv(program, gl.GL_LINK_STATUS) != gl.GL_TRUE:
        log = gl.glGetProgramInfoLog(program).decode()
        gl.glDeleteProgram(program)
        raise RuntimeError(f"program link failed:\n{log}")

    gl.glDetachShader(program, vertex)
    gl.glDetachShader(program, fragment)
    gl.glDeleteShader(vertex)
    gl.glDeleteShader(fragment)
    return program


class Program:
    """Thin wrapper so call sites read as program.set_mat4(name, value)."""

    def __init__(self, vertex_source, fragment_source):
        self.handle = link_program(vertex_source, fragment_source)
        self._locations = {}

    def use(self):
        gl.glUseProgram(self.handle)

    def location(self, name):
        if name not in self._locations:
            self._locations[name] = gl.glGetUniformLocation(self.handle, name)
        return self._locations[name]

    def set_mat4(self, name, matrix):
        # Our maths is column-vector convention (M @ v, translation in the last
        # column) and numpy keeps it row-major. OpenGL wants column-major bytes,
        # so we upload the transpose: M.T in row-major memory is M in column-major.
        self.set_mat4_data(name, np.ascontiguousarray(np.asarray(matrix, np.float32).T))

    def set_mat4_data(self, name, data):
        """Upload a matrix already transposed to column-major float32."""
        location = self.location(name)
        if location >= 0:
            gl.glUniformMatrix4fv(location, 1, gl.GL_FALSE, data)

    def set_mat4_array(self, name, matrices):
        """Upload a whole mat4[] uniform (bone palette) in one call."""
        matrices = np.asarray(matrices, np.float32)
        if len(matrices) == 0:
            return
        location = self.location(name)
        if location < 0:
            location = self.location(name + "[0]")
        if location < 0:
            return
        data = np.ascontiguousarray(matrices.transpose(0, 2, 1))
        gl.glUniformMatrix4fv(location, len(data), gl.GL_FALSE, data)

    def set_mat3(self, name, matrix):
        self.set_mat3_data(name, np.ascontiguousarray(np.asarray(matrix, np.float32).T))

    def set_mat3_data(self, name, data):
        """Upload a 3x3 already transposed to column-major float32."""
        location = self.location(name)
        if location >= 0:
            gl.glUniformMatrix3fv(location, 1, gl.GL_FALSE, data)

    def set_vec3(self, name, vector):
        location = self.location(name)
        if location >= 0:
            gl.glUniform3f(location, float(vector[0]), float(vector[1]), float(vector[2]))

    def set_vec2(self, name, vector):
        location = self.location(name)
        if location >= 0:
            gl.glUniform2f(location, float(vector[0]), float(vector[1]))

    def set_float(self, name, value):
        location = self.location(name)
        if location >= 0:
            gl.glUniform1f(location, float(value))

    def set_int(self, name, value):
        location = self.location(name)
        if location >= 0:
            gl.glUniform1i(location, int(value))

    def set_texture(self, name, unit, texture):
        location = self.location(name)
        if location < 0:
            return
        gl.glActiveTexture(gl.GL_TEXTURE0 + unit)
        gl.glBindTexture(gl.GL_TEXTURE_2D, texture)
        gl.glUniform1i(location, unit)


def load_program(vertex_path, fragment_path, common_path=None):
    """Build a Program, injecting shared GLSL right after #version."""
    vertex_source = read_shader_file(vertex_path)
    fragment_source = read_shader_file(fragment_path)

    if common_path is not None:
        common = read_shader_file(common_path)
        vertex_source = inject_after_version(vertex_source, common)
        fragment_source = inject_after_version(fragment_source, common)

    return Program(vertex_source, fragment_source)
